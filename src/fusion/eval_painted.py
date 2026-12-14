"""Official nuScenes eval for a painted model (wraps src.inference.nuscenes_eval).

    python -m src.fusion.eval_painted --paint <tag> --ckpt outputs/checkpoints/<run>/best.pt
"""
import os
import sys

from src.fusion.train_painted import pop_paint


def main():
    tag, rest = pop_paint(sys.argv[1:])
    os.environ["PAINT_TAG"] = tag
    import src.inference.nuscenes_eval as E
    from src.fusion.painted_dataset import PaintedNuScenesDetection
    E.NuScenesDetection = PaintedNuScenesDetection
    sys.argv = [sys.argv[0]] + rest
    E.main()


if __name__ == "__main__":
    main()
