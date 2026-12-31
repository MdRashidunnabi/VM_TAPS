import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Evaluate VM-TAPS and export ranked gallery tracklets.")
    parser.add_argument("--data-root", default="data/AG-VPReID")
    parser.add_argument("--output_dir", default="logs/run")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--eval_case", choices=("case1", "case2"), default="case1")
    parser.add_argument("--date", choices=("all_day", "23.10.16_PM"), default="all_day")
    parser.add_argument("--altitude", choices=("15", "30", "80", "120", "all"), default="all")
    parser.add_argument("--custom_output_dir", help="Output subdirectory under --output_dir")
    parser.add_argument("--sort_order", default="ascending")
    parser.add_argument("--num_vis", default=10, type=int)
    parser.add_argument("--rank_vis", default=10, type=int)
    parser.add_argument("--rankings-only", action="store_true", help="Export rankings for a split with hidden identity labels")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="Additional YACS KEY VALUE pairs")
    args = parser.parse_args()
    checkpoint = args.checkpoint or Path(args.output_dir) / "best_model.pth.tar"
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    subset = "all"
    if args.date != "all_day" or args.altitude != "all":
        subset = f"{args.date}_all_ids_{args.altitude}_meters"
    mode = "blind" if args.rankings_only else "results"
    result_dir = args.custom_output_dir or f"{mode}/{args.eval_case}/{subset}"
    flags = ["--rankings-only"] if args.rankings_only else []
    subprocess.run([
        sys.executable, str(Path(__file__).with_name("eval_all.py")), *flags,
        "--sort", args.sort_order, "--num_vis", str(args.num_vis), "--rank_vis", str(args.rank_vis),
        "--vis_output_dir", result_dir, "DATASETS.ROOT_DIR", args.data_root,
        "DATASETS.SUBSET", subset, "DATASETS.EVAL_CASE", args.eval_case,
        "OUTPUT_DIR", args.output_dir, "TEST.WEIGHT", str(checkpoint), *args.opts,
    ], check=True)


if __name__ == "__main__":
    main()
