"""Fusion step 4: train PointPillars on painted points. Same trainer as the main
path (src.training.train), only the dataset is swapped for the painted one.

    python -m src.fusion.train_painted --paint <tag> --dataset nuscenes --run-name F_painted_B ...
Every other flag is passed straight to src.training.train (--set, --epochs, ...).
"""
import os
import sys


def pop_paint(argv):
    if "--paint" not in argv:
        raise SystemExit("--paint <tag> is required")
    i = argv.index("--paint")
    tag = argv[i + 1]
    return tag, argv[:i] + argv[i + 2:]


def main():
    tag, rest = pop_paint(sys.argv[1:])
    os.environ["PAINT_TAG"] = tag                     # inherited by DataLoader workers
    import src.training.train as T
    from src.fusion.painted_dataset import PaintedNuScenesDetection
    T.NuScenesDetection = PaintedNuScenesDetection
    sys.argv = [sys.argv[0]] + rest
    T.main()


if __name__ == "__main__":
    main()
