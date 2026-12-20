import time

from foursight.warmup import warm_up


def test_warm_up_does_nothing_under_cpython_unless_forced():
    # (this suite runs on CPython; under PyPy the first call would search)
    import platform

    if platform.python_implementation() != "PyPy":
        assert warm_up(5, log=None) == 0


def test_forced_warm_up_searches_recorded_positions_and_stops_on_time():
    started = time.perf_counter()
    count = warm_up(2.0, per_search=0.3, force=True, log=None)

    assert count >= 1
    assert time.perf_counter() - started < 6.0


def test_warm_up_specs_only_warms_timed_specs():
    from foursight.warmup import warm_up_specs
    import foursight.warmup as w

    calls = []
    real = w.warm_up
    w.warm_up = lambda seconds, spec, **k: calls.append((seconds, spec))

    try:
        warm_up_specs(["random", "placement:auto:tm2", "placement:auto:tm2",
                       "placement:3"], 40)
        warm_up_specs(["placement:auto"], 0)
    finally:
        w.warm_up = real

    assert calls == [(40.0, "placement:auto:tm2")]
