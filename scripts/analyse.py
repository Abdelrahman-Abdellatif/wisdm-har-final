"""Make every table and figure in the report from results/ (no numbers are typed by hand)."""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wisdm_har import metrics  # noqa: E402
from wisdm_har.data import ACTIVITIES  # noqa: E402

R, FIG, TAB = Path("results"), Path("figures"), Path("results/tables")
FIG.mkdir(exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
KEY = {}
for line in Path("activity_key.txt").read_text().splitlines():
    if "=" not in line:
        continue
    n, c = [x.strip() for x in line.split("=")]
    KEY[c] = n
NAMES = [KEY[c] for c in ACTIVITIES]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C_BASE, C_IMP, C_RF, C_GREY = "#7a7a7a", "#1f5fa8", "#c06a1a", "#bbbbbb"
LABEL = {"rf": "S1 Random Forest", "baseline": "S2 DeepConvLSTM baseline", "improved": "S3 DeepConvLSTM improved",
         "clean_only": "S3a clean data only", "window_norm_only": "S3b clean + window norm", "planned": "S3p planned variant (window norm + aug)"}

# ---------------- development phase ----------------
dev = [json.load(open(f)) for f in sorted(glob.glob(str(R / "dev" / "*.json")))]
if dev:
    d = pd.DataFrame([{k: r.get(k) for k in ["config", "fold", "seed", "shuffled", "best_epoch", "minutes",
                                               "accuracy", "macro_f1", "subj_f1_mean", "subj_f1_sd", "subj_f1_min", "ece"]}
                      | {"tag": r["tag"]} for r in dev])
    d.to_csv(TAB / "dev_runs.csv", index=False)
    main = d[~d["tag"].str.contains("SHUFFLED|_BF")]
    agg = main.groupby("config").agg(n_folds=("fold", "count"), macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                                     subj_f1_mean=("subj_f1_mean", "mean"), subj_f1_min=("subj_f1_min", "mean"),
                                     best_epoch_median=("best_epoch", "median"), minutes=("minutes", "sum")).round(4)
    agg.to_csv(TAB / "dev_summary.csv")
    print(agg.to_string())
    # learning curves for DL configs on fold 0
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for r in dev:
        if r["fold"] != 0 or "history" not in r or "SHUFFLED" in r["tag"] or "_BF" in r["tag"]:
            continue
        if r["config"] not in ("baseline", "baseline_lr1e-3", "clean_only", "clean_augment", "improved_lr1e-3"):
            continue    # keep the figure readable; all curves are in results/dev/*.json
        h = pd.DataFrame(r["history"])
        col = {"baseline": "#bbbbbb", "baseline_lr1e-3": "#333333", "improved": "#8fb3dd", "improved_lr1e-3": "#9b5de5",
               "clean_only": "#2a9d8f", "window_norm_only": "#9b5de5",
               "clean_augment": C_IMP, "clean_augment_rot180": "#f4a261"}.get(r["config"], "k")
        nm = {"baseline": "S2, lr 1e-4", "baseline_lr1e-3": "S2, lr 1e-3 (final S2)", "clean_only": "clean data only",
              "clean_augment": "clean + aug (final S3)", "improved_lr1e-3": "planned S3 (window norm + aug)"}[r["config"]]
        ax[0].plot(h.epoch, h.train_loss, color=col, label=nm); ax[0].plot(h.epoch, h.val_loss, color=col, ls="--")
        ax[1].plot(h.epoch, h.val_macro_f1, color=col, label=nm)
    ax[0].set(xlabel="epoch", ylabel="cross-entropy", title="Loss (solid: train, dashed: validation people)")
    ax[1].set(xlabel="epoch", ylabel="macro-F1", title="Validation macro-F1, dev fold 0")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fig_learning_curves.png", dpi=170); plt.close(fig)

# ---------------- locked test ----------------
fin = {}
for f in sorted(glob.glob(str(R / "final" / "*_seed*.json"))):
    r = json.load(open(f)); fin.setdefault(r["solution"], []).append(r)
if fin:
    rows = []
    for sol, rs in fin.items():
        df = pd.DataFrame(rs)
        ps = pd.DataFrame([r["per_subject"] for r in rs]).mean(0)       # mean over seeds per subject
        rows.append({"solution": LABEL.get(sol, sol), "seeds": len(rs),
                     "accuracy": f"{df.accuracy.mean():.3f} ± {df.accuracy.std(ddof=1):.3f}",
                     "macro_F1": f"{df.macro_f1.mean():.3f} ± {df.macro_f1.std(ddof=1):.3f}",
                     "subject_F1_mean": f"{ps.mean():.3f}", "subject_F1_sd": f"{ps.std(ddof=1):.3f}",
                     "worst_subject_F1": f"{ps.min():.3f} ({ps.idxmin()})",
                     "ECE": f"{df.ece.mean():.3f} ± {df.ece.std(ddof=1):.3f}",
                     "NLL": f"{df.nll.mean():.3f}"})
    t = pd.DataFrame(rows); t.to_csv(TAB / "final_comparison.csv", index=False); print(t.to_string())
    subj_mean = {sol: pd.DataFrame([r["per_subject"] for r in rs]).mean(0).to_dict() for sol, rs in fin.items()}
    subj_mean = {s: {int(k): v for k, v in d.items()} for s, d in subj_mean.items()}
    pairs = [("improved", "baseline"), ("improved", "rf"), ("baseline", "rf"), ("clean_only", "baseline"),
             ("window_norm_only", "clean_only"), ("improved", "window_norm_only"), ("planned", "baseline"), ("improved", "planned")]
    comp = []
    for a_, b_ in pairs:
        if a_ in subj_mean and b_ in subj_mean:
            c = metrics.paired_bootstrap(subj_mean[a_], subj_mean[b_])
            comp.append({"comparison": f"{LABEL[a_]} minus {LABEL[b_]}", **{k: c[k] for k in
                         ["mean_diff", "ci_low", "ci_high", "n_improved", "n_subjects", "wilcoxon_p"]}})
    pd.DataFrame(comp).round(4).to_csv(TAB / "paired_comparisons.csv", index=False)
    print(pd.DataFrame(comp).round(4).to_string())
    pd.DataFrame(subj_mean).round(4).to_csv(TAB / "per_subject_f1.csv")

    # per-subject figure
    order = ["rf", "baseline", "improved"]
    order = [o for o in order if o in subj_mean]
    subjects = sorted(subj_mean[order[0]])
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ypos, last = {}, -1.0
    for s in sorted(subjects, key=lambda s: subj_mean[order[-1]][s]):     # spread labels so they do not overlap
        last = max(subj_mean[order[-1]][s], last + 0.022); ypos[s] = last
    for s in subjects:
        ax.plot(range(len(order)), [subj_mean[o][s] for o in order], color=C_GREY, lw=0.8, zorder=1)
        ax.text(len(order) - 0.9, ypos[s], str(s), fontsize=6.5, va="center", color="#555")
    for i, o in enumerate(order):
        v = [subj_mean[o][s] for s in subjects]
        ax.scatter([i] * len(v), v, color={"rf": C_RF, "baseline": C_BASE, "improved": C_IMP}[o], s=18, zorder=2)
        ax.plot([i - 0.2, i + 0.2], [np.mean(v)] * 2, color="k", lw=2)
    ax.set_xticks(range(len(order)), [LABEL[o] for o in order], fontsize=8)
    ax.set_ylabel("macro-F1 of one test person (mean of 5 seeds)")
    ax.set_title("Locked test: each line is one of the 11 test people; black bar = mean")
    fig.tight_layout(); fig.savefig(FIG / "fig_per_subject.png", dpi=170); plt.close(fig)

    # confusion matrices (all seeds pooled)
    for sol in [o for o in ("baseline", "improved") if o in fin]:
        ys, ps_ = [], []
        for seed in range(5):
            p = R / "final" / f"{sol}_seed{seed}.npz"
            if p.exists():
                z = np.load(p); ys.append(z["y"]); ps_.append(z["pred"])
        cm = metrics.confusion(np.concatenate(ys), np.concatenate(ps_))
        np.savetxt(TAB / f"confusion_{sol}.csv", cm, delimiter=",", fmt="%.4f")
        fig, ax = plt.subplots(figsize=(6.2, 5.4))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(18), NAMES, rotation=90, fontsize=7); ax.set_yticks(range(18), NAMES, fontsize=7)
        for i in range(18):
            for j in range(18):
                if cm[i, j] >= 0.05:
                    ax.text(j, i, f"{cm[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=5.5,
                            color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{LABEL[sol]}: row-normalised confusion, test people, 5 seeds pooled", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.7); fig.tight_layout()
        fig.savefig(FIG / f"fig_confusion_{sol}.png", dpi=170); plt.close(fig)
        # per class F1
    pcs = {}
    from sklearn.metrics import f1_score
    for sol in fin:
        vals = []
        for seed in range(5):
            p = R / "final" / f"{sol}_seed{seed}.npz"
            if p.exists():
                z = np.load(p); vals.append(f1_score(z["y"], z["pred"], average=None, labels=list(range(18)), zero_division=0))
        pcs[LABEL.get(sol, sol)] = np.mean(vals, 0)
    pc = pd.DataFrame(pcs, index=NAMES).round(3); pc.to_csv(TAB / "per_class_f1.csv"); print(pc.to_string())

    # reliability diagram
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.plot([0, 1], [0, 1], color="k", lw=0.8, ls=":")
    for sol, col in (("rf", C_RF), ("baseline", C_BASE), ("improved", C_IMP)):
        p = R / "final" / f"{sol}_seed0.npz"
        if not p.exists():
            continue
        z = np.load(p); conf = z["prob"].max(1); ok = z["pred"] == z["y"]
        edges = np.linspace(0, 1, 11); xs, ys2 = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() > 20:
                xs.append(conf[m].mean()); ys2.append(ok[m].mean())
        ax.plot(xs, ys2, "o-", color=col, label=LABEL[sol], ms=3)
    ax.set(xlabel="mean confidence in bin", ylabel="accuracy in bin", title="Reliability (seed 0, test people)")
    ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(FIG / "fig_reliability.png", dpi=170); plt.close(fig)

    # selective prediction: accuracy vs coverage
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    cov_rows = []
    for sol, col in (("rf", C_RF), ("baseline", C_BASE), ("improved", C_IMP)):
        p = R / "final" / f"{sol}_seed0.npz"
        if not p.exists():
            continue
        z = np.load(p); conf = z["prob"].max(1); ok = z["pred"] == z["y"]
        o = np.argsort(-conf); cum = np.cumsum(ok[o]) / np.arange(1, len(o) + 1)
        cov = np.arange(1, len(o) + 1) / len(o)
        ax.plot(cov, cum, color=col, label=LABEL[sol])
        for c in (0.5, 0.8, 1.0):
            cov_rows.append({"solution": LABEL[sol], "coverage": c, "accuracy": float(cum[int(c * len(o)) - 1])})
    pd.DataFrame(cov_rows).round(3).to_csv(TAB / "coverage.csv", index=False)
    ax.set(xlabel="share of windows answered (most confident first)", ylabel="accuracy on answered windows",
           title="Answering only confident windows (seed 0)")
    ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(FIG / "fig_coverage.png", dpi=170); plt.close(fig)

# ---------------- dataset challenge test ----------------
rows = []
for f in sorted(glob.glob(str(R / "challenge" / "challenge_*.json"))):
    model = Path(f).stem.split("_")[1]
    for r in json.load(open(f)):
        rows.append({"model": model, "fold": r["fold"], "random": r["random_split"]["macro_f1"],
                     "subject": r["subject_split"]["macro_f1"]})
if rows:
    c = pd.DataFrame(rows); c.to_csv(TAB / "challenge.csv", index=False)
    g = c.groupby("model")[["random", "subject"]].agg(["mean", "std", "count"]).round(3); print(g.to_string())
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for i, m in enumerate(sorted(c.model.unique())):
        s = c[c.model == m]
        ax.bar(i - 0.18, s.random.mean(), 0.36, color="#8fb3dd", yerr=s.random.std() if len(s) > 1 else None, capsize=3,
               label="random window split" if i == 0 else None)
        ax.bar(i + 0.18, s.subject.mean(), 0.36, color=C_IMP, yerr=s.subject.std() if len(s) > 1 else None, capsize=3,
               label="split by person" if i == 0 else None)
    ax.set_xticks(range(c.model.nunique()), {"dcl": "DeepConvLSTM (improved)", "rf": "Random Forest"} and
                  [{"dcl": "DeepConvLSTM (improved)", "rf": "Random Forest"}[m] for m in sorted(c.model.unique())])
    ax.set_ylabel("macro-F1 (development people)"); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Same model, same people, different split")
    fig.tight_layout(); fig.savefig(FIG / "fig_challenge.png", dpi=170); plt.close(fig)

# ---------------- development figure: mean dev macro-F1 per candidate ----------------
if dev:
    agg2 = main.groupby("config")["macro_f1"].agg(["mean", "std", "count"])
    agg2 = agg2.sort_values("mean")
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    cols = [C_RF if c.startswith("rf_") else C_IMP if c.startswith("clean_aug") else C_BASE if c.startswith("baseline")
            else "#9b5de5" for c in agg2.index]
    ax.barh(range(len(agg2)), agg2["mean"], xerr=agg2["std"], color=cols, capsize=2)
    NICE = {"baseline": "S2 baseline, lr 1e-4 (reference)", "baseline_lr1e-3": "S2 baseline, lr 1e-3",
            "improved": "planned S3 (window norm + aug), lr 1e-4", "improved_lr1e-3": "planned S3 (window norm + aug), lr 1e-3",
            "clean_augment": "S3 clean + aug 30°, lr 1e-3", "clean_augment_rot180": "S3 clean + aug 180°, lr 1e-3",
            "clean_only": "ablation: clean data only", "window_norm_only": "ablation: clean + window norm",
            "rf_mfsqrt_msl1": "S1 RF, sqrt features, leaf 1", "rf_mfsqrt_msl5": "S1 RF, sqrt features, leaf 5",
            "rf_mf0.3_msl1": "S1 RF, 30% features, leaf 1", "rf_mf0.3_msl5": "S1 RF, 30% features, leaf 5"}
    ax.set_yticks(range(len(agg2)), [f"{NICE.get(c, c)} ({int(n)} fold{'s' if n > 1 else ''})" for c, n in zip(agg2.index, agg2["count"])], fontsize=7)
    ax.set_xlim(0.5, 0.75); ax.set_xlabel("mean validation macro-F1 over development folds (bar: ±1 sd over folds)")
    ax.set_title("Development phase: every candidate that was tried")
    fig.tight_layout(); fig.savefig(FIG / "fig_dev_candidates.png", dpi=170); plt.close(fig)

# ---------------- frame check figure ----------------
fc = TAB / "frame_check_per_subject.csv"
if fc.exists():
    f = pd.read_csv(fc)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    for g, col in (("other", C_GREY), ("1637-1640", "#e63946")):
        s = f[f.group == g]
        ax[0].scatter(s.walk_acc_mean_x, s.walk_acc_mean_y, color=col, s=20, label=f"{g} ({len(s)} dev people)")
        ax[1].scatter(s.sit_acc_within_sd, s.walk_acc_within_sd, color=col, s=20)
    for _, r in f[f.group != "other"].iterrows():
        ax[0].annotate(int(r.subject), (r.walk_acc_mean_x, r.walk_acc_mean_y), fontsize=7)
    ax[0].set(xlabel="mean accelerometer x while walking (m/s²)", ylabel="mean accelerometer y while walking (m/s²)",
              title="Where gravity points")
    ax[1].set(xlabel="within-window sd while sitting (m/s²)", ylabel="within-window sd while walking (m/s²)",
              title="Signal spread")
    ax[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(FIG / "fig_frame_check.png", dpi=170); plt.close(fig)

# ---------------- extra final-test analyses ----------------
if fin:
    # per seed and seed-paired comparison
    per_seed = pd.DataFrame([{"solution": r["solution"], "seed": r["seed"], "macro_f1": r["macro_f1"],
                              "accuracy": r["accuracy"], "subj_f1_mean": r["subj_f1_mean"], "ece": r["ece"],
                              "minutes": r.get("minutes")} for rs in fin.values() for r in rs]).sort_values(["solution", "seed"])
    per_seed.round(4).to_csv(TAB / "final_per_seed.csv", index=False)
    wins = []
    for a_, b_ in (("improved", "baseline"), ("improved", "rf"), ("baseline", "rf"), ("planned", "baseline")):
        if a_ in fin and b_ in fin:
            A = per_seed[per_seed.solution == a_].set_index("seed").macro_f1
            B = per_seed[per_seed.solution == b_].set_index("seed").macro_f1
            common = A.index.intersection(B.index)
            wins.append({"comparison": f"{a_} vs {b_}", "seeds": len(common), "a_better": int((A[common] > B[common]).sum()),
                         "min_diff": float((A[common] - B[common]).min()), "max_diff": float((A[common] - B[common]).max())})
    pd.DataFrame(wins).round(4).to_csv(TAB / "seed_wins.csv", index=False); print(pd.DataFrame(wins).round(4).to_string())
    # most frequent confusions of the improved model
    for sol in [o for o in ("improved", "baseline", "rf") if o in fin]:
        cm = None
        for seed in range(5):
            p = R / "final" / f"{sol}_seed{seed}.npz"
            if p.exists():
                z = np.load(p)
                c = metrics.confusion(z["y"], z["pred"])
                cm = c if cm is None else cm + c
        cm = cm / cm.sum(1, keepdims=True)
        top = [(NAMES[i], NAMES[j], cm[i, j]) for i in range(18) for j in range(18) if i != j]
        top = sorted(top, key=lambda t: -t[2])[:10]
        pd.DataFrame(top, columns=["true", "predicted", "share_of_true_class"]).round(3).to_csv(TAB / f"top_confusions_{sol}.csv", index=False)
    # error analysis by activity group (from the dataset description: non-hand, hand-general, eating)
    groups = {"non-hand": "ABCDEM", "hand (general)": "FGOPQRS", "eating": "HIJKL"}
    rows = []
    for sol in fin:
        for seed in range(5):
            p = R / "final" / f"{sol}_seed{seed}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            for g, codes in groups.items():
                idx = [ACTIVITIES.index(c) for c in codes]
                m = np.isin(z["y"], idx)
                rows.append({"solution": sol, "seed": seed, "group": g, "accuracy": float((z["pred"][m] == z["y"][m]).mean()),
                             "share_predicted_inside_group": float(np.isin(z["pred"][m], idx).mean())})
    gdf = pd.DataFrame(rows).groupby(["solution", "group"])[["accuracy", "share_predicted_inside_group"]].mean().round(3)
    gdf.to_csv(TAB / "group_accuracy.csv"); print(gdf.to_string())

# ---------------- sanity runs (development people only) ----------------
san = [json.load(open(f)) for f in glob.glob(str(R / "dev" / "*SHUFFLED*.json")) + glob.glob(str(R / "dev" / "*_BF*.json"))]
if san:
    s = pd.DataFrame([{"tag": r["tag"], "accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "best_epoch": r["best_epoch"],
                       **(r.get("order_check") or {})} for r in san]).round(4)
    s.to_csv(TAB / "sanity_dl.csv", index=False); print(s.to_string())

# ---------------- error analysis: the odd-frame test person 1638 ----------------
if fin and "improved" in fin:
    rows, conf_rows = [], []
    for sol in [o for o in ("rf", "baseline", "improved") if o in fin]:
        for seed in range(5):
            p = R / "final" / f"{sol}_seed{seed}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            for s in np.unique(z["subject"]):
                m = z["subject"] == s
                conf_rows.append({"solution": sol, "seed": seed, "subject": int(s), "mean_confidence": float(z["prob"][m].max(1).mean()),
                                  "accuracy": float((z["pred"][m] == z["y"][m]).mean())})
            m = z["subject"] == 1638
            for c in np.unique(z["y"][m]):
                k = m & (z["y"] == c)
                rows.append({"solution": sol, "seed": seed, "activity": NAMES[c], "recall": float((z["pred"][k] == c).mean()),
                             "most_predicted": NAMES[np.bincount(z["pred"][k], minlength=18).argmax()]})
    e = pd.DataFrame(rows)
    e = e.groupby(["activity", "solution"]).agg(recall=("recall", "mean"),
                                                 most_predicted=("most_predicted", lambda v: v.mode().iloc[0])).unstack("solution")
    e.round(2).to_csv(TAB / "error_1638.csv"); print(e.round(2).to_string())
    cdf = pd.DataFrame(conf_rows).groupby(["solution", "subject"])[["mean_confidence", "accuracy"]].mean().round(3)
    cdf.to_csv(TAB / "confidence_per_subject.csv")
    ci = cdf.loc["improved"]
    print("improved: mean confidence 1638 =", ci.loc[1638, "mean_confidence"], "; other test people min =",
          ci.drop(1638)["mean_confidence"].min(), "max =", ci.drop(1638)["mean_confidence"].max())
