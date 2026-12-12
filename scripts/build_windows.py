"""Build window caches for both pipelines and write the split file.

Usage: python scripts/build_windows.py --data <path to wisdm-dataset>
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wisdm_har import data, splits  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, type=Path)
ap.add_argument("--out", default=Path("cache"), type=Path)
a = ap.parse_args()
a.out.mkdir(exist_ok=True)

sp = splits.make_splits()
h = splits.save_splits(sp, Path("splits/splits.json"))
print("split file sha256:", h)
print("test subjects:", sp["test_subjects"])

# hop 40 (60 % overlap, as in Cavalcante et al. 2023) for validation and test,
# hop 100 (no overlap) for training, to fit the CPU budget (documented in the report).
for pipe, hop in (("clean", 40), ("clean", 100), ("raw", 100)):
    t = time.time()
    w = data.make_windows(a.data, splits.ALL_SUBJECTS, pipeline=pipe, hop=hop)
    data.save_windows(w, a.out / f"windows_{pipe}_h{hop}.npz")
    print(f"{pipe} hop {hop}: {len(w.y)} windows, {time.time()-t:.0f}s")
