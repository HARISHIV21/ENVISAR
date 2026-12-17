from run_synthetic_suite import make_random_scene


def test_random_scene_is_reproducible_and_varies_by_seed():
    a = make_random_scene(123)
    b = make_random_scene(123)
    c = make_random_scene(124)
    assert a.target.center == b.target.center
    assert a.target.feature_angle_deg == b.target.feature_angle_deg
    assert a.target.center != c.target.center or a.target.feature_angle_deg != c.target.feature_angle_deg
    assert len(a.obstacles) == 4


def test_synthetic_outcome_model_is_strategy_independent():
    import numpy as np
    from src.evaluation.experiment import _simulate_outcome
    # Identical measured evidence and random seed must produce identical outcomes.
    a = _simulate_outcome(0.8, 0.4, np.random.default_rng(77))
    b = _simulate_outcome(0.8, 0.4, np.random.default_rng(77))
    assert a == b
