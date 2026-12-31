import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Train VM-TAPS on labeled AG-VPReID tracklets.")
    parser.add_argument("--data-root", default="data/AG-VPReID")
    parser.add_argument("--output_dir", default="logs/run")
    parser.add_argument("--eval_case", choices=("case1", "case2"), default="case1")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="Additional YACS KEY VALUE pairs")
    args = parser.parse_args()
    subprocess.run([
        sys.executable, str(Path(__file__).with_name("train.py")),
        "DATASETS.ROOT_DIR", args.data_root, "DATASETS.EVAL_CASE", args.eval_case,
        "OUTPUT_DIR", args.output_dir, *args.opts,
    ], check=True)


if __name__ == "__main__":
    main()
