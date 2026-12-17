# Methodology and assumptions

## Camera projection
For pixel `(u,v)` and depth `Z`, the pinhole model computes:
`X=(u-cx)Z/fx`, `Y=(v-cy)Z/fy`, `Z=Z`.

## Candidate feasibility
A candidate is filtered using workspace bounds, travel budget, approximate straight-line obstacle intersection and target field of view.

## Viewpoint scores
`S_geo = V_target - lambda * d`
`S_sem = V_feature - lambda * d`

`V_target` is estimated by ray sampling points on the target box surface. `V_feature` is currently an angular proxy based on the known feature azimuth in the synthetic scene. It does not yet model handle geometry, obstacle ray-occlusion, or camera pixel-level visibility; it must not be described as physically measured handle visibility. These are simulation metrics, not learned model predictions.

## Verification
A second observation is associated to the initial target using a 3D distance gate. The simulated observation interface provides a class hypothesis and confidence; the decision logic returns confirmed, contradicted or unresolved.

## Experimental design
Each strategy is evaluated over the same deterministic synthetic scene/trial inputs. The observation model now applies one shared evidence equation to all strategies (`0.5 × target visibility + 0.5 × feature proxy`) to avoid strategy-specific outcome weighting. A small synthetic detector-error probability is included. Planning runtime is measured around candidate generation and scoring; fixed and predefined baselines do not run the planner and therefore report 0 ms. Runtime varies by machine/run. Results are not real-world performance claims.
