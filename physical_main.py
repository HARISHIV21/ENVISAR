"""Benchmark already-recorded RGB-D views; no robot motion is performed."""
from pathlib import Path
import argparse, csv, json
import numpy as np
from PIL import Image, ImageDraw
from src.physical.session import load_session
from src.physical.analysis import analyse_view, rank_measured_views, verify_cross_view
from src.physical.evaluation import evaluate_captures


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session", help="Folder containing view_XX subfolders")
    ap.add_argument("--output", default="results/real_rgbd")
    args = ap.parse_args()
    frames = load_session(args.session)
    if len(frames) < 2:
        ap.error("At least two recorded views are required.")
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    ranking = rank_measured_views(frames[0], frames[1:])
    rows = []
    for r in ranking["candidates"]:
        rows.append({
            "view": r["view"],
            "valid_depth_fraction": r["valid_depth_fraction"],
            "target_depth_coverage": r["target_depth_coverage"],
            "handle_depth_coverage": r["handle_depth_coverage"],
            "travel_distance_m": r["travel_distance_m"],
            "geometric_score": r["geometric_score"],
            "semantic_score": r["semantic_score"],
            "point_count": r["point_count"],
            "pose_source": r["pose_source"],
            "point_cloud_scope": r["point_cloud_scope"],
        })
    with (out/"recorded_view_scores.csv").open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Compact contact sheet of actual RGB and depth frames.
    thumbs=[]
    for frame in frames:
        rgb=Image.fromarray(frame.rgb).convert("RGB")
        d=np.asarray(frame.depth_m, dtype=float)
        valid=np.isfinite(d) & (d>0)
        if valid.any():
            lo,hi=np.percentile(d[valid],[2,98])
            norm=np.zeros(d.shape,dtype=np.uint8)
            norm[valid]=np.clip((d[valid]-lo)/max(hi-lo,1e-6)*255,0,255).astype(np.uint8)
        else:
            norm=np.zeros(d.shape,dtype=np.uint8)
        depth_img=Image.fromarray(norm).convert("RGB")
        rgb.thumbnail((320,240)); depth_img.thumbnail((320,240))
        panel=Image.new("RGB",(660,280),"white")
        panel.paste(rgb,(0,30)); panel.paste(depth_img,(330,30))
        ImageDraw.Draw(panel).text((8,8),f"{frame.name}: RGB | depth",fill="black")
        thumbs.append(panel)
    cols=2; rows_n=(len(thumbs)+cols-1)//cols
    sheet=Image.new("RGB",(cols*660,rows_n*280),(235,235,235))
    for i,img in enumerate(thumbs): sheet.paste(img,((i%cols)*660,(i//cols)*280))
    sheet.save(out/"rgbd_contact_sheet.png")
    # Ranking plot from the measured values.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels=[r["view"] for r in rows]
    x=np.arange(len(rows))
    fig,ax=plt.subplots(figsize=(max(8,len(rows)*1.2),4.8))
    ax.bar(x-0.18,[r["geometric_score"] for r in rows],0.36,label="Geometric score")
    ax.bar(x+0.18,[r["semantic_score"] for r in rows],0.36,label="Semantic score")
    ax.set_xticks(x,labels,rotation=20); ax.set_ylabel("Measured coverage − travel penalty")
    ax.set_title("Ranking of recorded RGB-D viewpoints"); ax.legend(); fig.tight_layout()
    fig.savefig(out/"recorded_view_ranking.png",dpi=180); plt.close(fig)
    eval_rows=[{
        "view": f.name, "strategy": f.metadata.get("strategy"),
        "observed_label": f.metadata.get("observed_label"),
        "ground_truth_label": f.metadata.get("ground_truth_label"),
        "travel_distance_m": (float(np.linalg.norm(f.pose[:3,3]-frames[0].pose[:3,3])) if f is not frames[0] else 0.0)
    } for f in frames]
    physical_eval=evaluate_captures(eval_rows,out/"physical_evaluation.csv")
    summary={
        "source_session":str(Path(args.session)),
        "view_count":len(frames),
        "pose_sources":{f.name:f.metadata.get("pose_source","unspecified") for f in frames},
        "target_masks_available":sum(f.target_mask is not None for f in frames),
        "handle_masks_available":sum(f.handle_mask is not None for f in frames),
        "geometric_best_view": ranking["geometric_best"]["view"] if ranking["geometric_best"] else None,
        "semantic_best_view": ranking["semantic_best"]["view"] if ranking["semantic_best"] else None,
        "scope":"Ranks only supplied recorded views; does not synthesize viewpoints or command a robot.",
        "physical_label_evaluation":physical_eval,
    }
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(f"Recorded RGB-D analysis complete: {len(frames)} views -> {out.resolve()}")


if __name__=="__main__":
    main()
