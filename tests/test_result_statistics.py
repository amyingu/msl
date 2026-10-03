from msl.results.scheduling import _mean_std


def test_scheduling_summary_uses_sample_sd_and_missing_singleton_sd():
    mean, sample_sd = _mean_std([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert sample_sd == 1.0
    assert _mean_std([2.0]) == (2.0, None)
    assert _mean_std([]) == (None, None)
