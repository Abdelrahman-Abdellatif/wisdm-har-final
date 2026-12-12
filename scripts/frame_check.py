"""Dataset challenge evidence: do subjects 1637-1640 use another sensor axis frame?
Development subjects only (the test people are not opened). Uses walking (A) and sitting (D) windows
of the clean pipeline. Writes results/challenge/frame_check.json and results/tables/frame_check.csv."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wisdm_har import data, splits  # noqa: E402

sp = splits.load_splits(Path("splits/splits.json"))
dev = [s for f in sp["dev_folds"] for s in f]
w = data.load_windows(Path("cache/windows_clean_h100.npz"))
m = np.isin(w.subject, dev)
X, y, s = w.X[m], w.y[m], w.subject[m]
odd = {1637, 1638, 1639, 1640}
rows = []
for subj in sorted(set(s.tolist())):
    r = {"subject": subj, "group": "1637-1640" if subj in odd else "other"}
    for act, name in [(0, "walk"), (3, "sit")]:
        k = (s == subj) & (y == act)
        if not k.any():
            continue
        acc = X[k][:, :, :3]; gyr = X[k][:, :, 3:]
        mean = acc.mean(axis=(0, 1))
        r.update({f"{name}_acc_mean_x": mean[0], f"{name}_acc_mean_y": mean[1], f"{name}_acc_mean_z": mean[2],
                  f"{name}_gyro_mag": np.linalg.norm(gyr, axis=2).mean(),
                  f"{name}_acc_within_sd": acc.std(axis=1).mean()})
    rows.append(r)
df = pd.DataFrame(rows)
Path("results/tables").mkdir(parents=True, exist_ok=True)
df.to_csv("results/tables/frame_check_per_subject.csv", index=False)
g = df.groupby("group").agg(["mean", "std", "count"]).round(3)
cols = ["walk_acc_mean_x", "walk_acc_mean_y", "walk_gyro_mag", "sit_acc_within_sd", "walk_acc_within_sd"]
summ = df.groupby("group")[cols].mean().round(3)
summ["n_people"] = df.groupby("group").size()
summ.to_csv("results/tables/frame_check.csv")
print(summ.to_string())
Path("results/challenge").mkdir(parents=True, exist_ok=True)
(Path("results/challenge") / "frame_check.json").write_text(summ.to_json(indent=1))
