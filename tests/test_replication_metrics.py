from replication.metrics import summarize_lens_suite


def test_historical_pass_at_k_is_weighted_over_intermediate_labels() -> None:
    rows = [
        {"ranks": {"a": {"rank": 1}, "b": {"rank": 100}}},
        {"ranks": {"c": {"rank": 1}}},
    ]

    summary = summarize_lens_suite(rows, expected_intermediates=3, ks=(1, 10))

    assert summary["items"] == 2
    assert summary["scored_items"] == 2
    assert summary["scored_intermediates"] == 3
    assert summary["expected_intermediates"] == 3
    assert summary["pass_at"]["1"] == {"hits": 2, "total": 3, "rate": 2 / 3}
    assert summary["pass_at"]["10"] == {"hits": 2, "total": 3, "rate": 2 / 3}


def test_coverage_reports_unscored_items_and_intermediates() -> None:
    rows = [
        {"ranks": {"a": None}},
        {"ranks": {"b": {"rank": 10}, "c": None}},
    ]

    summary = summarize_lens_suite(rows, expected_intermediates=3, ks=(10,))

    assert summary["items"] == 2
    assert summary["scored_items"] == 1
    assert summary["scored_intermediates"] == 1
    assert summary["expected_intermediates"] == 3
    assert summary["coverage"] == 1 / 3
    assert summary["pass_at"]["10"] == {"hits": 1, "total": 1, "rate": 1.0}
