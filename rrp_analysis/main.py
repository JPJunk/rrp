import argparse
import os
import config as cfg
from loader.stream_loader import SnapshotStream
from observables.registry import build_pipeline
from plots import run_all_plots
from plots.network_maps import render_video_frame_sweep

def extract_observables() -> None:
    """Single-pass extraction of all registered observables from raw snapshots."""
    os.makedirs(cfg.CSV_DIR, exist_ok=True)
    stream = SnapshotStream(cfg.RAW_STEPS_DIR)
    pipeline = build_pipeline(cfg.CSV_DIR)

    if len(stream) == 0:
        print(f"No .pkl snapshots found in '{cfg.RAW_STEPS_DIR}'.")
        return

    print(f"Processing snapshots from '{cfg.RAW_STEPS_DIR}' (every {cfg.SNAPSHOT_INTERVAL_FULL} steps)...")

    for snapshot in stream.every(cfg.SNAPSHOT_INTERVAL_FULL):
        for observable, writer in pipeline:
            result = observable.measure(snapshot)
            writer.write(result)

        print(f"Step {snapshot.step} processed (N={snapshot.node_count}, E={snapshot.event_count})")

def generate_plots() -> None:
    """Run all post-processing diagnostic and summary plots."""
    os.makedirs(cfg.PLOTS_DIR, exist_ok=True)
    print("Generating plots...")
    run_all_plots(
        final_pkl_path=cfg.FINAL_PKL_PATH,
        csv_dir=cfg.CSV_DIR,
        out_dir=cfg.PLOTS_DIR,
    )

def main() -> None:
    parser = argparse.ArgumentParser(description="RRP Simulation Analysis & Plotting Suite")
    parser.add_argument(
        "--video",
        action="store_true",
        help="Render dark-background 2x2 video frames (steps 1000 to 25000, stride 40)",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Skip CSV extraction and regenerate plots from existing CSVs",
    )
    args = parser.parse_args()

    if args.video:
        render_video_frame_sweep(
            raw_steps_dir=cfg.RAW_STEPS_DIR,
            out_dir=os.path.join(cfg.OUTPUT_DIR, "video_frames"),
            start_step=1,
            end_step=cfg.FINAL_STEP,
            stride=cfg.SNAPSHOT_INTERVAL_FULL,
        )
    else:
        if not args.plots_only:
            extract_observables()
        generate_plots()

    print("Done.")

if __name__ == "__main__":
    main()

