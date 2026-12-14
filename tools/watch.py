"""Live status of the phase 4b runs. Ctrl+C to stop (doesn't touch training).

    python tools\\watch.py
"""
import csv
import os
import time

RUNS = ["B_thin_0.2m_10sw_lr2e-3", "C_coarse_0.256m_10sw_lr2e-3",
        "D_thin_0.2m_1sw_lr2e-3", "E_thin_0.2m_10sw_lr1e-3"]
EPOCHS = 10
LOGS = os.path.join(os.path.dirname(__file__), "..", "outputs", "logs")


def read(run):
    p = os.path.join(LOGS, run, "train_log.csv")
    if not os.path.isfile(p):
        return None, None
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    started = os.path.getctime(os.path.dirname(p))
    return rows, started


def main():
    while True:
        os.system("cls" if os.name == "nt" else "clear")
        print(time.strftime("%H:%M:%S"), "  (refreshes every 30 s, Ctrl+C to quit)\n")
        left_s = 0.0
        for run in RUNS:
            rows, started = read(run)
            if rows is None:
                print(f"{run:<32} waiting")
                left_s += EPOCHS * 600
                continue
            done = len(rows)
            times = [float(r["epoch_time_s"]) for r in rows if r["epoch_time_s"]]
            per = times[-1] if times else 600.0
            last = rows[-1] if rows else {}
            maps = [(r["epoch"], r["val_mAP"]) for r in rows if r.get("val_mAP")]
            bar = "#" * done + "." * (EPOCHS - done)
            line = f"{run:<32} [{bar}] {done}/{EPOCHS}"
            if last:
                line += f"  loss {float(last['loss']):.3f}  {per / 60:.1f} min/epoch"
            if maps:
                line += f"  mAP {float(maps[-1][1]):.3f} (ep {maps[-1][0]})"
            if done < EPOCHS:
                since = time.time() - started - sum(times)
                line += f"  | epoch {done} running {max(0, since) / 60:.0f} min"
                left_s += (EPOCHS - done) * per - max(0, since)
            print(line)
        print(f"\nall runs done in about {left_s / 3600:.1f} h  (~{time.strftime('%H:%M', time.localtime(time.time() + left_s))})")
        time.sleep(30)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
