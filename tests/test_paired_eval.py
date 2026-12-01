"""Checks for the paired evaluation and the follow-up experiments."""

import json
import subprocess
import sys
from pathlib import Path

import torch

from haarsae import tree
from haarsae.config import load_config
from haarsae.data import ActivationStore
from haarsae.haar import haar_energy
from haarsae.metrics import (
    compute_class_means,
    fit_linear_probe,
    sae_level_feature_fn,
    subtree_ablation_selectivity,
)
from haarsae.metrics.ablation import _matched_removal
from haarsae.sae import TopKSAE
from haarsae.train import train
from haarsae.utils import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def _case(B=64, k=8, D=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    vals = torch.rand(B, k, generator=g) + 0.1
    dirs = torch.nn.functional.normalize(torch.randn(B, k, D, generator=g), dim=-1)
    eligible = torch.rand(B, k, generator=g) > 0.3
    order = torch.rand(B, k, generator=g).argsort(dim=1)
    return vals, dirs, eligible, order


def test_matched_removal_hits_mass_target_exactly():
    vals, dirs, eligible, order = _case()
    target = 0.5 * (vals * eligible).sum(1)  # always reachable
    frac, capped = _matched_removal(vals, dirs, eligible, order, target, "mass")
    assert not capped.any()
    assert torch.all(frac[~eligible] == 0)
    assert torch.allclose((frac * vals).sum(1), target, atol=1e-5)


def test_matched_removal_hits_norm_target_or_caps():
    vals, dirs, eligible, order = _case()
    target = torch.full((vals.shape[0],), 0.6)
    frac, capped = _matched_removal(vals, dirs, eligible, order, target, "norm")
    assert torch.all(frac[~eligible] == 0)
    norm = ((frac * vals).unsqueeze(-1) * dirs).sum(1).norm(dim=1)
    assert torch.allclose(norm[~capped], target[~capped], atol=1e-4)
    assert torch.all(norm[capped] < target[capped])


def _labelled_store(n=256, D=16, n_classes=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, n_classes, (n,), generator=g)
    acts = torch.randn(n, D, generator=g) + 3.0 * torch.randn(n_classes, D, generator=g)[labels]
    return ActivationStore(acts, labels), n_classes


def test_ablation_matched_controls_report_ratios():
    store, n_classes = _labelled_store()
    model = TopKSAE(d=4, k=4, input_dim=16)
    probe = fit_linear_probe(store, n_classes, epochs=3)
    base = subtree_ablation_selectivity(model, store, probe, levels=[2, 3])
    out = subtree_ablation_selectivity(model, store, probe, levels=[2, 3], matched_controls=True)
    for h in (2, 3):
        rec = out["levels"][h]
        assert rec["ratio"] == base["levels"][h]["ratio"]  # count control unchanged
        for by in ("mass", "norm"):
            assert 0.0 <= rec[f"capped_frac_{by}"] <= 1.0
            assert rec[f"drop_random_{by}"] == rec[f"drop_random_{by}"]
            assert -1.0 <= rec[f"drop_random_uncapped_{by}"] <= 1.0


def test_sparse_code_features_use_topk_latents():
    store, n_classes = _labelled_store()
    model = TopKSAE(d=4, k=2, input_dim=16)
    batch = store.acts[:32]
    z = model(batch).latents
    assert torch.equal(sae_level_feature_fn(model, 2, code="sparse")(batch),
                       tree.aggregate_to_level(z, 4, 2, reduce="sum"))
    M_relu, M_signed = compute_class_means(model, store, n_classes, code="sparse")
    M_dense, _ = compute_class_means(model, store, n_classes)
    assert torch.equal(M_relu, M_signed)
    assert torch.all(M_relu <= M_dense + 1e-6)  # top-k only zeroes entries


def test_orthonormal_haar_energy_is_tree_blind():
    """Why eq. 6 is not scale-normalised: with orthonormal level
    weights the Haar detail energy is permutation-invariant (Parseval), i.e. it
    carries no tree information. Eq. 6's weighting is what makes it tree-aware."""
    g = torch.Generator().manual_seed(0)
    t = torch.rand(8, 16, generator=g)
    perm = torch.randperm(16, generator=g)

    def orthonormal(x):
        e, cur, n = 0.0, x, 1
        while cur.shape[1] > 1:
            pairs = cur.reshape(x.shape[0], -1, 2)
            e = e + (n / 2) * ((pairs[..., 0] - pairs[..., 1]) ** 2).sum()
            cur, n = pairs.mean(-1), n * 2
        return e

    assert torch.allclose(orthonormal(t), orthonormal(t[:, perm]))
    assert torch.allclose(orthonormal(t), ((t - t.mean(1, keepdim=True)) ** 2).sum())
    assert not torch.allclose(haar_energy(t), haar_energy(t[:, perm]))


def test_init_ckpt_continues_from_given_weights(tmp_path):
    g = torch.Generator().manual_seed(0)
    for split, n in (("train", 256), ("val", 64)):
        torch.save({"acts": torch.randn(n, 32, generator=g), "labels": None},
                   tmp_path / f"{split}.pt")
    cfg = load_config(ROOT / "configs/smoke.yaml")
    cfg.data.activations_dir = str(tmp_path)
    cfg.out_dir = str(tmp_path / "src")
    cfg.train.epochs = 1
    train(cfg, device="cpu")

    cfg.out_dir = str(tmp_path / "cont")
    cfg.train.init_ckpt = str(tmp_path / "src/last.pt")
    cfg.lam.mode, cfg.lam.lambda_0 = "fixed", 0.0
    train(cfg, device="cpu")
    src = load_checkpoint(tmp_path / "src/last.pt")["model_state"]
    start = load_checkpoint(tmp_path / "cont/epoch0000.pt")["model_state"]
    end = load_checkpoint(tmp_path / "cont/last.pt")["model_state"]
    assert all(torch.equal(src[k], start[k]) for k in src)
    assert not torch.equal(src["W_dec"], end["W_dec"])


def test_aggregate_reports_both_pairs(tmp_path):
    files = []
    for s, (hf, fc, hc) in enumerate([(0.62, 0.52, 0.60), (0.63, 0.53, 0.61)]):
        arms = {name: {"fvu": 0.2, "clip": {"sparse_centered": {"0": v}},
                       "probe": {"sparse": {"8": v}}}
                for name, v in (("haar_fixed", hf), ("flat_clustered", fc), ("haar_clustered", hc))}
        if s == 0:  # Matryoshka arms are scored on the first pair only
            arms["matr_clustered"] = {"fvu": 0.3}
        f = tmp_path / f"s{s}.json"
        f.write_text(json.dumps({"arms": arms}))
        files.append(str(f))
    subprocess.run([sys.executable, str(ROOT / "scripts/aggregate_seeds.py"), *files,
                    "--out", str(tmp_path)], check=True, capture_output=True)
    md = (tmp_path / "decisive_control_multiseed.md").read_text()
    assert "`haar_fixed` minus `flat_clustered`" in md
    assert "`haar_clustered` minus `flat_clustered`" in md
    assert "| clip.sparse_centered.0 | +0.080" in md
    assert "`matr_clustered`" in md


def test_haar_alpha_interpolates_paper_to_tree_blind():
    g = torch.Generator().manual_seed(0)
    t = torch.rand(16, 64, generator=g)
    perm = torch.randperm(64, generator=g)
    paired = t[:, :32].repeat_interleave(2, dim=1)  # identical siblings: tree-structured data
    assert torch.equal(haar_energy(t, 0.0), haar_energy(t))  # alpha=0 is eq. 6
    # alpha=1: orthonormal == level-balanced == Parseval, so permuting leaves changes nothing
    blind = haar_energy(paired, 1.0)
    assert torch.allclose(blind, haar_energy(paired[:, perm], 1.0))
    centred = ((paired - paired.mean(1, keepdim=True)) ** 2).sum()
    assert torch.allclose(blind / haar_energy(t, 1.0), centred / ((t - t.mean(1, keepdim=True)) ** 2).sum())
    for alpha in (0.0, 0.5):  # tree-aware: structured data is cheaper than its permutation
        assert haar_energy(paired, alpha) < 0.9 * haar_energy(paired[:, perm], alpha)


def test_kernel_lift_rewards_semantically_close_siblings():
    from haarsae.metrics import kernel_semantic_lift
    C, d = 8, 3  # 8 classes, 8 leaves; sibling leaves fire on classes of one "genus"
    S = torch.eye(C) * 0.5 + 0.5 * (torch.arange(C)[:, None] // 2 == torch.arange(C)[None] // 2)
    M = torch.zeros(C, 8)
    for leaf in range(8):
        M[leaf, leaf] = 1.0  # leaf i fires on class i; classes 2j, 2j+1 share a genus
    lift = kernel_semantic_lift(M, S, d, levels_from_leaf=[0], top_n=1)
    assert lift[0]["sib"] > lift[0]["rand"]
    shuffled = kernel_semantic_lift(M[:, [0, 2, 4, 6, 1, 3, 5, 7]], S, d, levels_from_leaf=[0], top_n=1)
    assert shuffled[0]["lift"] < lift[0]["lift"]


def test_cub_ap_and_node_selection():
    sys.path.insert(0, str(ROOT / "scripts"))
    from cub_attributes import average_precision, select_node
    g = torch.Generator().manual_seed(0)
    label = torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.bool)
    assert average_precision(torch.tensor([6., 5, 4, 3, 2, 1]), label, g) == 1.0
    assert abs(average_precision(torch.tensor([1., 2, 3, 4, 5, 6]), label, g) - (1 / 5 + 2 / 6) / 2) < 1e-6
    ties = [average_precision(torch.zeros(6), label, g) for _ in range(400)]
    assert abs(sum(ties) / len(ties) - 0.48) < 0.05  # random tie-break ~ chance, not 0 or 1
    F = torch.rand(40, 8, generator=g)
    F[:10, 5] += 3.0  # node 5 fires on the positives
    assert select_node(F, F.std(0), torch.arange(10), torch.arange(10, 40)) == 5


def test_cub_attributes_end_to_end(tmp_path):
    g = torch.Generator().manual_seed(0)
    cub, root = tmp_path / "CUB_200_2011", tmp_path / "root" / "val"
    (cub / "attributes").mkdir(parents=True)
    imgs, cls, att = [], [], []
    for i in range(160):  # 8 species x 20 images
        sp = i // 20 + 1
        rel = f"{sp:03d}.Bird_{sp}/img_{i:04d}.jpg"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"")
        imgs.append(f"{i + 1} {rel}")
        cls.append(f"{i + 1} {sp}")
        for a in range(1, 313):
            att.append(f"{i + 1} {a} {int((i + a) % 3 == 0)} 4 0")
    (cub / "images.txt").write_text("\n".join(imgs))
    (cub / "image_class_labels.txt").write_text("\n".join(cls))
    (cub / "attributes" / "image_attribute_labels.txt").write_text("\n".join(att))
    acts = tmp_path / "acts"
    acts.mkdir()
    torch.save({"acts": torch.randn(160, 32, generator=g), "labels": None}, acts / "val.pt")
    torch.save({"acts": torch.randn(256, 32, generator=g), "labels": None}, acts / "train.pt")
    cfg = load_config(ROOT / "configs/smoke.yaml")
    cfg.data.activations_dir, cfg.out_dir, cfg.train.epochs = str(acts), str(tmp_path / "sae"), 1
    train(cfg, device="cpu")
    ck = str(tmp_path / "sae/last.pt")
    subprocess.run([sys.executable, str(ROOT / "scripts/cub_attributes.py"), "--haar", ck, "--flat", ck,
                    "--activations-dir", str(acts), "--cub-dir", str(cub), "--image-root", str(root),
                    "--levels", "6", "4", "--shots", "2", "3", "--draws", "2", "--min-pos", "5",
                    "--detector-steps", "20", "--cluster-samples", "64", "--device", "cpu",
                    "--out", str(tmp_path / "out")], check=True, capture_output=True,
                   env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    arms = json.loads((tmp_path / "out/cub_attributes.json").read_text())["arms"]
    assert set(arms) == {"haar_fixed", "flat_clustered", "haar_clustered", "haar_random"}
    m = arms["haar_fixed"]["cub"]
    assert {"ap_n2", "cov_n3", "er_target", "er_spec", "er_capped"} <= set(m)
    assert 0 <= m["ap_n3"]["4"] <= 1


def test_seed_match_finds_permuted_nodes():
    sys.path.insert(0, str(ROOT / "scripts"))
    from seed_reproducibility import match
    g = torch.Generator().manual_seed(0)
    F = torch.rand(500, 16, generator=g)
    best, shared = match(F, F[:, torch.randperm(16, generator=g)], 0.7)
    assert abs(best - 1) < 1e-5 and shared == 1.0  # same nodes, any order
    best, shared = match(F, torch.rand(500, 16, generator=g), 0.7)
    assert best < 0.3 and shared == 0.0


def test_sibling_merge_is_lossless_for_duplicate_siblings():
    sys.path.insert(0, str(ROOT / "scripts"))
    from sibling_merge import merged_decoders
    cfg = load_config(ROOT / "configs/smoke.yaml")
    m = TopKSAE(d=cfg.model.d, k=cfg.model.k, input_dim=cfg.model.input_dim)
    with torch.no_grad():  # siblings share one decoder direction
        m.W_dec.copy_(m.W_dec[:, ::2].repeat_interleave(2, dim=1))
    x = torch.randn(256, cfg.model.input_dim, generator=torch.Generator().manual_seed(0))
    avg, refit = merged_decoders(m, x, cfg.model.d - 1, 64)
    assert torch.allclose(avg, m.W_dec.t()[::2], atol=1e-5)
    full = m(x).recon
    c = tree.aggregate_to_level(m(x).latents, m.d, m.d - 1, reduce="sum")
    assert torch.allclose(m.b_pre + c @ avg, full, atol=1e-4)


def test_label_propagation_prefers_nearest_named_relative():
    sys.path.insert(0, str(ROOT / "scripts"))
    from label_propagation import propagate
    d = 3  # 8 atoms; atom i belongs to class i // 2, so siblings share a class
    prof = torch.nn.functional.one_hot(torch.arange(8) // 2, 4).float()
    named = torch.tensor([1, 0, 0, 0, 1, 0, 0, 0], dtype=torch.bool)
    pred, dist = propagate(prof, named, d)
    assert pred[1] == 0 and dist[1] == 1      # sibling named
    assert pred[2] == 0 and dist[2] == 2      # cousin named
    assert pred[5] == 2 and dist[5] == 1
    assert dist[6] == 2 and pred[6] == 2      # nearest named relative is atom 4


def test_meta_family_stats_and_hypernyms():
    sys.path.insert(0, str(ROOT / "scripts"))
    from meta_sae import family_stats
    from absorption_repair import hypernyms
    support = torch.zeros(8, 2, dtype=torch.bool)
    support[[0, 1], 0] = True   # siblings when placed at leaves 0, 1
    support[[2, 4], 1] = True
    st = family_stats(support, torch.tensor([0, 1, 4, 7, 2, 3, 5, 6]), cap=16, seed=0)
    assert st["sib"] == 0.5 and st["near"] == 0.5 and st["dist"] == 2.0  # family 2: leaves 4,2 -> distance 3
    H = hypernyms([["root", "a", "c0"], ["root", "a", "c1"], ["root", "b", "c2"]], 2, 2)
    assert set(H) == {"a"} and H["a"].tolist() == [True, True, False]
