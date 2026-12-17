"""Run the 3D Scene Inspection & Active Viewpoint Planning demo."""
from pathlib import Path
from src.simulation.scene import make_demo_scene
from src.evaluation.experiment import run_experiment
from src.visualization.plots import make_figures

def main():
    output = "results"
    scene = make_demo_scene()
    rows, summary = run_experiment(scene, output_dir=output, repeats=20, seed=21)
    make_figures(scene, rows, summary, output_dir=output)
    print("\\n3D Scene Inspection & Active Viewpoint Planning")
    print("Simulation complete. Outputs saved in ./results/")
    print("\\nStrategy summary:")
    for name, metrics in summary.items():
        print(f"- {name:11s}: confirmed={metrics['confirmed']:2d}, "
              f"contradicted={metrics['contradicted']:2d}, unresolved={metrics['unresolved']:2d}, "
              f"mean travel={metrics['mean_travel_distance_m']:.2f} m")
    print("\\nFigures:")
    for p in sorted(Path(output, "figures").glob("*.png")):
        print(f"  {p}")

if __name__ == "__main__":
    main()
