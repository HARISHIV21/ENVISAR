"""Generate presentation-friendly figures."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.perception.rgbd import (estimate_target_visibility, feature_visibility_samples)
from src.planning.candidates import generate_candidates
from src.planning.scoring import score_candidates, choose_view
from src.geometry.camera import CameraModel

def make_figures(scene, rows, summary, output_dir="results"):
    out = Path(output_dir)/"figures"
    out.mkdir(parents=True, exist_ok=True)
    cam = CameraModel()
    candidates = generate_candidates(scene, cam, count=24, max_travel=4.8)
    score_candidates(candidates, scene, cam)
    geo, sem = choose_view(candidates, "geometric"), choose_view(candidates, "semantic")

    fig, ax = plt.subplots(figsize=(9, 7))
    for obs in scene.obstacles:
        x,z = obs.center[0], obs.center[2]
        sx,sz = obs.size[0], obs.size[2]
        ax.add_patch(plt.Rectangle((x-sx/2,z-sz/2),sx,sz,fc="0.55",ec="black",alpha=.7))
        ax.text(x,z,obs.name,ha="center",va="center",fontsize=8)
    t=scene.target
    ax.add_patch(plt.Rectangle((t.center[0]-t.size[0]/2,t.center[2]-t.size[2]/2),
                               t.size[0],t.size[2],fc="#4C9BE8",ec="black",alpha=.8))
    ax.text(t.center[0],t.center[2],"TARGET",ha="center",va="center",weight="bold")
    sx,sz=scene.start_xy
    ax.scatter([sx],[sz],marker="*",s=180,c="black",label="Initial robot pose")
    for c in candidates:
        ax.scatter(c.x,c.z,c="#aaaaaa" if c.feasible else "#dddddd",s=25,
                   marker="o" if c.feasible else "x")
    if geo:
        ax.scatter([geo.x],[geo.z],s=150,marker="D",c="#e07a2d",label="Geometric NBV")
    if sem:
        ax.scatter([sem.x],[sem.z],s=150,marker="P",c="#299d68",label="Semantic NBV")
    # Draw simplified top-down camera viewing frustums for the selected poses.
    fov = np.deg2rad(cam.horizontal_fov_deg / 2.0)
    for candidate, colour, label in ((geo, "#e07a2d", "Geometric camera FOV"),
                                     (sem, "#299d68", "Semantic camera FOV")):
        if candidate is None:
            continue
        length = 1.35
        for side in (-1.0, 1.0):
            bearing = candidate.yaw + side * fov
            ax.plot([candidate.x, candidate.x + length*np.sin(bearing)],
                    [candidate.z, candidate.z + length*np.cos(bearing)],
                    linestyle="--", linewidth=1.2, color=colour, alpha=0.8,
                    label=label if side < 0 else None)
        ax.annotate("", xy=(candidate.x + 0.8*np.sin(candidate.yaw),
                             candidate.z + 0.8*np.cos(candidate.yaw)),
                    xytext=(candidate.x, candidate.z),
                    arrowprops=dict(arrowstyle="->", color=colour, lw=1.5))
    ax.set(title="Synthetic indoor scene and candidate viewpoints",xlabel="World X (m)",ylabel="World Z (m)")
    ax.axis("equal"); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(out/"scene_and_views.png",dpi=170); plt.close(fig)

    # Depth-derived point cloud from initial pose.
    from src.perception.rgbd import render_depth
    depth = render_depth(scene, scene.start_xy, np.arctan2(t.center[0]-sx,t.center[2]-sz), cam)
    pts = cam.project_depth_to_points(depth)
    fig = plt.figure(figsize=(9,6))
    ax = fig.add_subplot(111, projection="3d")
    if len(pts):
        # Display in camera coordinates; downsample for legibility.
        pts=pts[::max(1,len(pts)//5000)]
        ax.scatter(pts[:,0],pts[:,2],-pts[:,1],s=1,c=pts[:,2],cmap="viridis")
    ax.set(title="Point cloud projected from synthetic depth",xlabel="Camera X (m)",ylabel="Camera Z (m)",zlabel="Camera -Y (m)")
    fig.tight_layout(); fig.savefig(out/"point_cloud.png",dpi=170); plt.close(fig)

    # Explicit handle visibility diagnostic for the two selected NBV poses.
    fig = plt.figure(figsize=(12, 5.5))
    for subplot, (candidate, label, colour) in enumerate(
            ((geo, "Geometric NBV", "#e07a2d"), (sem, "Semantic NBV", "#299d68")), 1):
        ax3 = fig.add_subplot(1, 2, subplot, projection="3d")
        if candidate is None:
            ax3.set_title(f"{label}: no feasible viewpoint")
            continue
        points, in_fov, visible = feature_visibility_samples(
            scene, (candidate.x, candidate.z), candidate.yaw, cam, samples_per_axis=7)
        hidden = in_fov & ~visible
        outside = ~in_fov
        if np.any(visible):
            ax3.scatter(points[visible, 0], points[visible, 2], points[visible, 1],
                        s=22, c="#299d68", label="Visible handle samples")
        if np.any(hidden):
            ax3.scatter(points[hidden, 0], points[hidden, 2], points[hidden, 1],
                        s=22, c="#d94841", label="Occluded handle samples")
        if np.any(outside):
            ax3.scatter(points[outside, 0], points[outside, 2], points[outside, 1],
                        s=12, c="#9ca3af", alpha=0.45, label="Outside camera FOV")
        camera_origin = np.array([candidate.x, 0.9, candidate.z])
        ax3.scatter(*camera_origin[[0, 2, 1]], marker="^", s=90, c=colour,
                    label="Camera position")
        fraction = float(np.count_nonzero(visible) / max(len(points), 1))
        ax3.set_title(f"{label} — handle visible: {fraction:.1%}")
        ax3.set_xlabel("World X (m)"); ax3.set_ylabel("World Z (m)"); ax3.set_zlabel("World Y (m)")
        ax3.legend(fontsize=7, loc="best")
    fig.suptitle("3D handle visibility: camera FOV and obstacle occlusion")
    fig.tight_layout(); fig.savefig(out/"handle_visibility.png", dpi=180); plt.close(fig)

    names=["fixed","predefined","geometric","semantic"]
    labels=["Fixed","Predefined","Geometric NBV","Semantic NBV"]
    confirmed=[summary[n]["confirmed"] for n in names]
    unresolved=[summary[n]["unresolved"] for n in names]
    contradicted=[summary[n]["contradicted"] for n in names]
    travel=[summary[n]["mean_travel_distance_m"] for n in names]
    fig, axes=plt.subplots(1,2,figsize=(11,4.5))
    x=np.arange(len(names))
    axes[0].bar(x,confirmed,label="Confirmed")
    axes[0].bar(x,unresolved,bottom=confirmed,label="Unresolved")
    axes[0].bar(x,contradicted,bottom=np.array(confirmed)+np.array(unresolved),label="Contradicted")
    axes[0].set_xticks(x,labels,rotation=18); axes[0].set_ylabel("Trials")
    axes[0].set_title("Synthetic verification outcomes"); axes[0].legend()
    axes[1].bar(x,travel)
    axes[1].set_xticks(x,labels,rotation=18); axes[1].set_ylabel("Mean travel distance (m)")
    axes[1].set_title("Movement cost")
    fig.tight_layout(); fig.savefig(out/"strategy_comparison.png",dpi=170); plt.close(fig)
