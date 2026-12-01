from haarsae.schedule import LambdaSchedule


def test_reverse_endpoints():
    s = LambdaSchedule(mode="reverse", lambda_0=4.0, lambda_T=0.0, total_steps=100)
    assert s.value(0) == 4.0
    assert abs(s.value(99) - 0.0) < 1e-9
    # monotone decreasing
    assert s.value(0) > s.value(50) > s.value(99)


def test_forward_is_mirror():
    rev = LambdaSchedule(mode="reverse", lambda_0=4.0, lambda_T=0.0, total_steps=100)
    fwd = LambdaSchedule(mode="forward", lambda_0=4.0, lambda_T=0.0, total_steps=100)
    # forward visits the same values in opposite order
    assert abs(fwd.value(0) - rev.value(99)) < 1e-9
    assert abs(fwd.value(99) - rev.value(0)) < 1e-9


def test_fixed_constant():
    s = LambdaSchedule(mode="fixed", lambda_0=3.0, total_steps=10)
    assert all(s.value(t) == 3.0 for t in range(10))


def test_clamping_and_single_step():
    s = LambdaSchedule(mode="reverse", lambda_0=4.0, lambda_T=0.0, total_steps=1)
    assert s.value(0) == 4.0
    # out-of-range steps clamp
    assert s.value(-5) == 4.0
    assert s.value(999) == 4.0
