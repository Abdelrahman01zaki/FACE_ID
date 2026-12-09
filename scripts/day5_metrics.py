"""Day 5: compare distance measures in PCA space for open-set identification on ORL.

Same protocol as Day 4 (scripts/day4_openset.py), only the distance measure changes.
For every measure and every seed:
  1. PCA is fitted on the 180 TRAIN images of the known people only.
  2. n_components is chosen on known VALIDATION (closed-set 1-NN accuracy with THIS measure;
     ties go to fewer components).
  3. The rejection threshold is chosen on (known val + unknown_val) with the EER rule.
  4. The test set is used ONCE with the frozen threshold.
The euclidean row must reproduce reports/results/day4_openset.json.

Decision rule fixed BEFORE running (the 8-of-10 cut-off is a guess, not a measurement):
  adopt a non-euclidean measure only if its mean AUROC is higher than euclidean AND it has
  a higher AUROC in at least 8 of the 10 seeds.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visionid.data import assert_disjoint, load_faces, open_set_split  # noqa: E402
from visionid.features import PCA  # noqa: E402
from visionid.knn import KNN  # noqa: E402
from visionid.metrics import MEASURES, embed  # noqa: E402
from visionid.openset import auroc_known_vs_unknown, choose_threshold, open_set_metrics  # noqa: E402
from visionid.preprocessing import preprocess_images  # noqa: E402

SEEDS = list(range(10))
GRID = [10, 20, 30, 40, 60, 80, 100, 120]
RES_DIR = ROOT / "reports" / "results"
KEYS = ["closed_set_acc_test", "DIR", "misID", "FRR", "FAR", "open_set_acc", "AUROC"]
MIN_WINS = 8


def fit_knn(pca, X, idx, y, measure):
    Z, metric = embed(pca.transform(X[idx]), measure, pca.explained_variance_)
    return KNN(k=1, metric=metric).fit(Z, y[idx])


def nn_info(knn, pca, X, idx, measure):
    """Nearest-neighbour distance and label for every probe (k = 1)."""
    Z, _ = embed(pca.transform(X[idx]), measure, pca.explained_variance_)
    d, nn = knn.kneighbors(Z, k=1)
    return d[:, 0], knn.y_[nn[:, 0]]


def run_seed(X, y, seed, measure):
    s = open_set_split(y, seed=seed)
    assert_disjoint(s["train"], s["val"], s["test"], s["unknown_val"], s["unknown_test"])
    tr, va, te = s["train"], s["val"], s["test"]
    uv, ut = s["unknown_val"], s["unknown_test"]

    pca = PCA().fit(X[tr])
    best_k, best_acc = GRID[0], -1.0
    for k in GRID:
        pca.set_n_components(k)
        knn = fit_knn(pca, X, tr, y, measure)
        _, pred = nn_info(knn, pca, X, va, measure)
        acc = float(np.mean(pred == y[va]))
        if acc > best_acc:  # strict > : ties go to fewer components
            best_k, best_acc = k, acc
    pca.set_n_components(best_k)
    knn = fit_knn(pca, X, tr, y, measure)

    dk_v, pk_v = nn_info(knn, pca, X, va, measure)
    du_v, _ = nn_info(knn, pca, X, uv, measure)
    thr, _ = choose_threshold(y[va], pk_v, dk_v, du_v, rule="eer")

    dk_t, pk_t = nn_info(knn, pca, X, te, measure)
    du_t, _ = nn_info(knn, pca, X, ut, measure)
    m = open_set_metrics(y[te], pk_t, dk_t, du_t, thr)
    m["n_components"] = int(best_k)
    m["closed_set_acc_test"] = float(np.mean(pk_t == y[te]))
    m["AUROC"] = auroc_known_vs_unknown(dk_t, du_t)
    return m


def check_against_day4(rows):
    path = RES_DIR / "day4_openset.json"
    if not path.exists():
        print("day4_openset.json not found: euclidean sanity check skipped")
        return
    old = json.loads(path.read_text(encoding="utf-8"))["per_seed"]
    ok = len(old) == len(rows)
    for a, b in zip(old, rows, strict=True):
        ok = ok and a["n_components"] == b["n_components"]
        for key in ("threshold", "DIR", "FAR", "FRR", "AUROC"):
            ok = ok and bool(np.isclose(a[key], b[key]))
    print(f"euclidean reproduces Day 4 exactly: {ok}")


def main():
    images, y = load_faces()
    X = preprocess_images(images)
    results = {}
    for measure in MEASURES:
        results[measure] = [run_seed(X, y, seed, measure) for seed in SEEDS]
        print(f"done: {measure}")

    print(f"\nMean +- std over {len(SEEDS)} seeds (test, threshold chosen on validation)")
    summary = {}
    for measure, rows in results.items():
        summary[measure] = {}
        print(f"\n{measure}")
        for key in KEYS:
            v = np.array([r[key] for r in rows])
            summary[measure][key] = {"mean": float(v.mean()), "std": float(v.std(ddof=1))}
            print(f"  {key:20s} {v.mean():.4f} +- {v.std(ddof=1):.4f}")
        print("  n_components:", [r["n_components"] for r in rows])

    check_against_day4(results["euclidean"])

    print("\nAUROC and DIR vs euclidean (seeds where the measure is higher / equal / lower)")
    base_auc = np.array([r["AUROC"] for r in results["euclidean"]])
    base_dir = np.array([r["DIR"] for r in results["euclidean"]])
    decision = {}
    for measure in MEASURES:
        if measure == "euclidean":
            continue
        auc = np.array([r["AUROC"] for r in results[measure]])
        dirs = np.array([r["DIR"] for r in results[measure]])
        wins = int(np.sum(auc > base_auc))
        ties = int(np.sum(auc == base_auc))
        losses = int(np.sum(auc < base_auc))
        adopt = bool(auc.mean() > base_auc.mean() and wins >= MIN_WINS)
        decision[measure] = adopt
        print(f"  {measure:12s} AUROC {wins}/{ties}/{losses} (mean diff {np.mean(auc - base_auc):+.4f})"
              f"  DIR {int(np.sum(dirs > base_dir))}/{int(np.sum(dirs == base_dir))}/"
              f"{int(np.sum(dirs < base_dir))} (mean diff {np.mean(dirs - base_dir):+.4f})"
              f"  adopt by the pre-set rule: {adopt}")

    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RES_DIR / "day5_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"per_seed": results, "summary": summary, "adopt": decision}, f, indent=2)
    print("saved reports/results/day5_metrics.json")


if __name__ == "__main__":
    main()
