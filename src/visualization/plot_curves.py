"""Plot loss + val AP from a run's train_log.csv. From the repo root:

    python -m src.visualization.plot_curves outputs/logs/<run>/train_log.csv
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(path):
    path = Path(path)
    rows = list(csv.DictReader(open(path)))
    ep = [int(r["epoch"]) for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for key, lab in (("loss", "total"), ("hm_loss", "heatmap (focal)"), ("reg_loss", "box regression (L1)")):
        a1.plot(ep, [float(r[key]) for r in rows], label=lab)
    a1.set_xlabel("epoch"); a1.set_ylabel("train loss"); a1.set_yscale("log"); a1.legend(); a1.grid(alpha=.3)
    ap_keys = [k for k in rows[0] if k.startswith("val_AP_")] + ["val_mAP"]
    for key in ap_keys:
        pts = [(int(r["epoch"]), float(r[key])) for r in rows if r[key] not in ("", "nan")]
        if pts:
            a2.plot(*zip(*pts), "o-", label=key.replace("val_AP_", "").replace("val_", ""))
    a2.set_xlabel("epoch"); a2.set_ylabel("val AP (BEV centre distance)"); a2.set_ylim(0, 1)
    a2.legend(); a2.grid(alpha=.3)
    fig.suptitle(path.parent.name)
    out = path.parent / "curves.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
