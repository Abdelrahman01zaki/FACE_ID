"""Day 3: KNN vs Gaussian Naive Bayes vs Decision Tree (entropy) on the SAME PCA features.

Honest-evaluation rules (same as Day 2):
  * PCA is fitted on TRAIN only.
  * For every model, hyper-parameters (PCA size + model setting) are chosen on VALIDATION only.
  * TEST is used once per seed for the final number.
  * Everything is repeated over several random splits (seeds) -> mean +/- std,
    because one split of 80 test images is too noisy to rank models.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from sklearn.tree import DecisionTreeClassifier

from visionid import data
from visionid.classifiers import GaussianNB
from visionid.data import assert_disjoint, closed_set_split
from visionid.features import PCA
from visionid.knn import KNN
from visionid.preprocessing import preprocess_images

FIG = ROOT / "reports" / "figures"
RES = ROOT / "reports" / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
NC_GRID = [20, 30, 40, 50, 75, 100]
GRIDS = {
    "KNN": [{"k": k} for k in (1, 3, 5, 7)],
    "GaussianNB": [{"var_smoothing": v} for v in (1e-9, 1e-3, 1e-2, 1e-1)],
    "DecisionTree": [{"max_depth": d} for d in (3, 5, 8, 12, None)],
}


def make(name, cfg, seed):
    if name == "KNN":
        return KNN(cfg["k"])
    if name == "GaussianNB":
        return GaussianNB(cfg["var_smoothing"])
    return DecisionTreeClassifier(criterion="entropy", max_depth=cfg["max_depth"], random_state=seed)


def run_seed(images, y, seed):
    sp = closed_set_split(y, seed=seed)
    assert_disjoint(sp["train"], sp["val"], sp["test"])
    X = {n: preprocess_images(images[sp[n]]) for n in ("train", "val", "test")}
    Y = {n: y[sp[n]] for n in X}

    t0 = time.perf_counter()
    pca = PCA().fit(X["train"])                       # TRAIN only
    t_pca = time.perf_counter() - t0
    Z = {}
    for nc in NC_GRID:
        pca.set_n_components(nc)
        Z[nc] = tuple(pca.transform(X[n]) for n in ("train", "val", "test"))

    out = {"_train_fingerprint": tuple(np.sort(sp["train"]).tolist()), "_pca_fit_s": t_pca}
    for name, grid in GRIDS.items():
        best = None
        for nc in NC_GRID:
            Ztr, Zva, _ = Z[nc]
            for ci, cfg in enumerate(grid):
                clf = make(name, cfg, seed).fit(Ztr, Y["train"])
                va = float(np.mean(clf.predict(Zva) == Y["val"]))
                key = (-va, nc, ci)                    # best val, then fewer comps, then first config
                if best is None or key < best[0]:
                    best = (key, nc, cfg, va)
        _, nc, cfg, va = best
        Ztr, _, Zte = Z[nc]
        t0 = time.perf_counter()
        clf = make(name, cfg, seed).fit(Ztr, Y["train"])
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = clf.predict(Zte)                       # TEST used once
        pred_s = time.perf_counter() - t0
        p, r, f1, _ = precision_recall_fscore_support(Y["test"], pred, average="macro", zero_division=0)
        out[name] = {"components": nc, "config": {k: v for k, v in cfg.items()},
                     "val_acc": va, "test_acc": float(np.mean(pred == Y["test"])),
                     "train_acc": float(np.mean(clf.predict(Ztr) == Y["train"])),
                     "precision": float(p), "recall": float(r), "f1": float(f1),
                     "fit_ms": fit_s * 1000, "predict_ms": pred_s * 1000}
    return out


images, y = data.load_faces()
runs = {}
for s in SEEDS:
    runs[s] = run_seed(images, y, s)
    print(f"seed {s:>2} done")

n_distinct = len({runs[s]["_train_fingerprint"] for s in SEEDS})
print(f"\nDistinct train splits across {len(SEEDS)} seeds: {n_distinct}")
if n_distinct == 1:
    print("WARNING: closed_set_split ignores the seed -> all runs are identical. Fix this first!")

print("\n== Chosen configuration per seed (selected on VALIDATION) ==")
for name in GRIDS:
    print(name)
    for s in SEEDS:
        r = runs[s][name]
        print(f"  seed {s:>2}: components={r['components']:>3}  {r['config']}  val={r['val_acc']*100:5.1f}%")

print("\n== TEST accuracy per seed (%) ==")
print("seed | " + " | ".join(f"{n:>12}" for n in GRIDS))
for s in SEEDS:
    print(f"{s:>4} | " + " | ".join(f"{runs[s][n]['test_acc']*100:12.2f}" for n in GRIDS))

metrics = ["test_acc", "train_acc", "precision", "recall", "f1", "fit_ms", "predict_ms"]
summary = {}
for name in GRIDS:
    summary[name] = {}
    for m in metrics:
        v = np.array([runs[s][name][m] for s in SEEDS])
        summary[name][m] = {"mean": float(v.mean()), "std": float(v.std(ddof=1))}

print(f"\n== Summary over {len(SEEDS)} splits (mean +/- std) ==")
hdr = f"{'model':<13}{'test acc %':>16}{'train acc %':>16}{'macro P %':>14}{'macro R %':>14}{'macro F1 %':>14}{'fit ms':>12}{'pred ms':>12}"
print(hdr)
for name in GRIDS:
    s_ = summary[name]
    f = lambda m, k=100, s_=s_: f"{s_[m]['mean']*k:6.2f}+/-{s_[m]['std']*k:4.2f}"
    print(f"{name:<13}{f('test_acc'):>16}{f('train_acc'):>16}{f('precision'):>14}{f('recall'):>14}{f('f1'):>14}"
          f"{s_['fit_ms']['mean']:12.2f}{s_['predict_ms']['mean']:12.2f}")
print("(PCA fit time, shared by all models, mean: "
      f"{np.mean([runs[s]['_pca_fit_s'] for s in SEEDS])*1000:.1f} ms)")

# paired comparison: same splits, so compare seed by seed
ka = np.array([runs[s]["KNN"]["test_acc"] for s in SEEDS])
for other in ("GaussianNB", "DecisionTree"):
    oa = np.array([runs[s][other]["test_acc"] for s in SEEDS])
    print(f"KNN beats {other} on {int(np.sum(ka > oa))}/{len(SEEDS)} splits "
          f"(ties: {int(np.sum(ka == oa))}); mean difference = {(ka - oa).mean()*100:.2f} points")

names = list(GRIDS)
means = [summary[n]["test_acc"]["mean"] * 100 for n in names]
stds = [summary[n]["test_acc"]["std"] * 100 for n in names]
plt.figure(figsize=(6, 4))
plt.bar(names, means, yerr=stds, capsize=6)
plt.ylabel("Test accuracy (%)")
plt.title(f"Classifiers on the same PCA features ({len(SEEDS)} random splits)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(FIG / "09_classifier_comparison.png", dpi=120); plt.close()

json.dump({"seeds": SEEDS, "nc_grid": NC_GRID, "summary": summary,
           "per_seed": {str(s): {n: runs[s][n] for n in GRIDS} for s in SEEDS}},
          open(RES / "day3_results.json", "w"), indent=2)
print("\nSaved figure 09 and reports/results/day3_results.json")