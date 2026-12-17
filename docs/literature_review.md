# Focused literature-review notes

This note is a study scaffold, not a completed systematic review.

- **Active perception:** a robot chooses an action to obtain a more informative observation rather than passively accepting the current image.
- **Next-best-view planning:** generate candidate camera poses, predict the information or visibility gained at each pose, then account for motion cost and feasibility.
- **Geometric versus semantic criteria:** geometric visibility rewards exposing more object surface; semantic criteria reward views expected to expose class-discriminative cues. A larger visible area does not necessarily mean better identity evidence.
- **Cross-view verification:** associate a later observation with the original 3D target and update the initial detection hypothesis.
- **Evaluation:** compare against fixed and predefined viewpoints using correct/incorrect confirmations, unresolved cases, occlusion level, travel distance and planning time.

For the CESI internship, connect these concepts to reachable viewpoint selection for a mobile robot in a static indoor scene. Add full bibliographic references only after reading and verifying the original papers listed in the internship brief.
