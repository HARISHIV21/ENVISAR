# System architecture

The prototype follows a perception–geometry–planning–verification–evaluation pipeline.

1. **Perception:** generate synthetic depth observations and project valid pixels into camera-frame XYZ.
2. **Geometry:** use a pinhole camera model and explicit world/camera coordinate conventions.
3. **Planning:** sample candidate robot-camera poses around the target; reject poses outside workspace, over travel budget, blocked by obstacle approximations, or outside target FOV.
4. **Scoring:** geometric score rewards estimated visible target surface; semantic score rewards visibility of a synthetic class-discriminative feature. Both subtract travel cost.
5. **Verification:** associate the second observation by 3D location and return confirmed, contradicted or unresolved.
6. **Evaluation:** compare fixed, predefined, geometric and semantic strategies over repeatable trials.

The reachability model is deliberately simplified and must be replaced by a robot-specific planner before deployment.
