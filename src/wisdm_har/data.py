"""Raw data loading, cleaning, resampling and windowing for the WISDM 2019 watch streams.

Two pipelines are implemented:
* ``clean``: the pipeline proposed in the colloquium plan (W3). Exact duplicate rows are removed,
  rows are sorted by timestamp, accelerometer and gyroscope are interpolated onto one exact 20 Hz
  grid (same watch clock) and windows that cross a recording gap > 1 s are dropped.
* ``raw``: an approximation of a typical published pipeline (no cleaning, used to train the
  baseline). Rows are kept in file order, duplicates are kept, and accelerometer and gyroscope rows
  are paired by their index inside each (subject, activity) recording, as is common when the
  synchronisation method is not reported.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FS = 20                      # target sampling rate (Hz)
STEP_NS = 50_000_000         # 50 ms in nanoseconds
GAP_NS = 1_000_000_000       # gaps longer than 1 s are treated as breaks
WIN = 100                    # 5 s windows (as in Cavalcante et al. 2023)
HOP = 40                     # 60 % overlap
ACTIVITIES = list("ABCDEFGHIJKLMOPQRS")   # 18 codes, no 'N'
ACT2IDX = {a: i for i, a in enumerate(ACTIVITIES)}


def read_activity_key(root: Path) -> dict[str, str]:
    out = {}
    for line in (root / "activity_key.txt").read_text().splitlines():
        m = re.match(r"\s*(.+?)\s*=\s*([A-Z])\s*$", line)
        if m:
            out[m.group(2)] = m.group(1)
    return out


def read_raw_file(path: Path) -> pd.DataFrame:
    """Read one raw WISDM file. Lines look like '1600,A,252207666810782,-0.36,8.79,1.05;'."""
    df = pd.read_csv(path, header=None, names=["subject", "activity", "t", "x", "y", "z"],
                     dtype={"activity": str}, skipinitialspace=True)
    df["z"] = pd.to_numeric(df["z"].astype(str).str.rstrip(";"), errors="raise")
    df["activity"] = df["activity"].str.strip()
    return df


def load_watch(root: Path, subject: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    acc = read_raw_file(root / "raw" / "watch" / "accel" / f"data_{subject}_accel_watch.txt")
    gyr = read_raw_file(root / "raw" / "watch" / "gyro" / f"data_{subject}_gyro_watch.txt")
    for df in (acc, gyr):
        if not (df["subject"] == subject).all():
            raise ValueError(f"subject id inside file differs from file name for {subject}")
    return acc, gyr


@dataclass
class Windows:
    X: np.ndarray          # (n, WIN, 6) float32: acc x,y,z then gyro x,y,z
    y: np.ndarray          # (n,) int64 activity index
    subject: np.ndarray    # (n,) int64
    start_ns: np.ndarray   # (n,) int64 window start time (clean) or row index (raw)
    key: np.ndarray        # (n,) bytes hash of window content (for leakage checks)


def _hash_rows(X: np.ndarray) -> np.ndarray:
    import hashlib
    return np.array([hashlib.sha1(np.ascontiguousarray(w).tobytes()).hexdigest() for w in X])


def _segment_breaks(t: np.ndarray) -> np.ndarray:
    """Return a boolean mask over intervals [t_i, t_{i+1}] that are gaps longer than GAP_NS."""
    return np.diff(t) > GAP_NS


def resample_axis(t: np.ndarray, v: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Linear interpolation x(t) = x_i + (x_{i+1}-x_i)(t-t_i)/(t_{i+1}-t_i)."""
    return np.interp(grid, t, v)


def gap_mask(t: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """True for grid points that fall inside a gap (> 1 s between two original samples)."""
    gaps = _segment_breaks(t)
    bad = np.zeros(len(grid), dtype=bool)
    for i in np.flatnonzero(gaps):
        bad |= (grid > t[i]) & (grid < t[i + 1])
    return bad


def clean_recording(acc: pd.DataFrame, gyr: pd.DataFrame):
    """Clean pipeline for one (subject, activity): dedup, sort, common 20 Hz grid, gap mask."""
    out = []
    for df in (acc, gyr):
        df = df.drop_duplicates(subset=["t", "x", "y", "z"]).sort_values("t")
        df = df.drop_duplicates(subset=["t"], keep="first")      # equal timestamps would break interp
        out.append(df)
    acc, gyr = out
    if len(acc) < 2 or len(gyr) < 2:
        return None
    t0 = max(acc["t"].iloc[0], gyr["t"].iloc[0])
    t1 = min(acc["t"].iloc[-1], gyr["t"].iloc[-1])
    if t1 - t0 < WIN * STEP_NS:
        return None
    grid = np.arange(t0, t1 + 1, STEP_NS, dtype=np.int64)
    cols = []
    bad = np.zeros(len(grid), dtype=bool)
    for df in (acc, gyr):
        t = df["t"].to_numpy(np.int64)
        for a in "xyz":
            cols.append(resample_axis(t.astype(np.float64), df[a].to_numpy(np.float64), grid.astype(np.float64)))
        bad |= gap_mask(t, grid)
    return grid, np.stack(cols, axis=1).astype(np.float32), bad


def raw_recording(acc: pd.DataFrame, gyr: pd.DataFrame):
    """Raw pipeline for one (subject, activity): file order, pair rows by index, no cleaning."""
    n = min(len(acc), len(gyr))
    if n < WIN:
        return None
    sig = np.concatenate([acc[["x", "y", "z"]].to_numpy(np.float32)[:n],
                          gyr[["x", "y", "z"]].to_numpy(np.float32)[:n]], axis=1)
    return np.arange(n, dtype=np.int64), sig, np.zeros(n, dtype=bool)


def make_windows(root: Path, subjects, pipeline: str = "clean", hop: int = HOP) -> Windows:
    Xs, ys, ss, ts = [], [], [], []
    for s in subjects:
        acc, gyr = load_watch(root, s)
        for act in ACTIVITIES:
            a = acc[acc["activity"] == act]
            g = gyr[gyr["activity"] == act]
            if len(a) == 0 or len(g) == 0:
                continue
            rec = clean_recording(a, g) if pipeline == "clean" else raw_recording(a, g)
            if rec is None:
                continue
            grid, sig, bad = rec
            for start in range(0, len(sig) - WIN + 1, hop):
                if bad[start:start + WIN].any():
                    continue
                Xs.append(sig[start:start + WIN]); ys.append(ACT2IDX[act]); ss.append(s); ts.append(grid[start])
    X = np.stack(Xs).astype(np.float32)
    return Windows(X=X, y=np.array(ys, np.int64), subject=np.array(ss, np.int64),
                   start_ns=np.array(ts, np.int64), key=_hash_rows(X))


def save_windows(w: Windows, path: Path) -> None:
    np.savez_compressed(path, X=w.X, y=w.y, subject=w.subject, start_ns=w.start_ns, key=w.key)


def load_windows(path: Path) -> Windows:
    d = np.load(path, allow_pickle=False)
    return Windows(X=d["X"], y=d["y"], subject=d["subject"], start_ns=d["start_ns"], key=d["key"])
