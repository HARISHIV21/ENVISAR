"""Cross-view association and conservative verification decision."""
import numpy as np

def associate_observation(initial_target_xyz, second_target_xyz, max_distance=0.75):
    if second_target_xyz is None:
        return False
    return float(np.linalg.norm(np.asarray(initial_target_xyz)-np.asarray(second_target_xyz))) <= max_distance

def verification_decision(associated, initial_class, second_class, confidence=0.85,
                          confirm_threshold=0.70):
    if not associated or second_class is None:
        return "UNRESOLVED"
    if second_class != initial_class:
        return "CONTRADICTED"
    if confidence >= confirm_threshold:
        return "CONFIRMED"
    return "UNRESOLVED"
