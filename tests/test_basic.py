from projeto.evaluation import bayes_threshold


def test_bayes_threshold():
    assert abs(bayes_threshold(1, 5) - 1 / 6) < 1e-12
    assert bayes_threshold(1, 1) == 0.5
