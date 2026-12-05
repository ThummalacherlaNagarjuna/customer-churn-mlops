from src.evaluate import calculate_metrics

def test_metrics_are_in_expected_range():
    metrics = calculate_metrics([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.8])
    assert 0 <= metrics["pr_auc"] <= 1
    assert 0 <= metrics["accuracy"] <= 1
