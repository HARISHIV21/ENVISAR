from src.planning.candidates import Candidate
from src.planning.scoring import candidate_score, rank_candidates, choose_view


def test_distance_penalty_changes_candidate_ranking():
    near = Candidate(0.0, 0.0, 0.0, 1.0,
                     geometric_visibility=0.70, semantic_visibility=0.60)
    far = Candidate(1.0, 1.0, 0.0, 2.0,
                    geometric_visibility=0.90, semantic_visibility=0.80)
    # With a strong enough travel penalty, the closer candidate wins.
    assert abs(candidate_score(near, "geometric", 0.25) - 0.45) < 1e-9
    assert abs(candidate_score(far, "geometric", 0.25) - 0.40) < 1e-9
    assert choose_view([near, far], "geometric", 0.25) is near


def test_rank_candidates_excludes_infeasible_candidates():
    valid = Candidate(0.0, 0.0, 0.0, 1.0,
                      geometric_visibility=0.8, semantic_visibility=0.5)
    blocked = Candidate(1.0, 1.0, 0.0, 0.1,
                        geometric_visibility=1.0, semantic_visibility=1.0,
                        feasible=False, rejection_reason="blocked_path")
    assert rank_candidates([blocked, valid], "geometric") == [valid]
