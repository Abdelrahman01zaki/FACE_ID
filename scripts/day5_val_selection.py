"""Day 5 follow-up: choose the distance measure on VALIDATION data only.

The Day 5 rule (scripts/day5_metrics.py) compared the measures on TEST AUROC. Here the same
rule is applied to the AUROC of known validation probes vs unknown validation probes. The
test images are never used: the test indices only go to assert_disjoint (the leakage check).

This is a post-hoc check, not a pre-registered selection: the test result was already known
when it was written. It asks whether data that is not the test set points to the same measure.
Rule (same as Day 5): a measure is chosen only if its mean validation AUROC is higher than
euclidean AND it is higher in at least MIN_WINS of the 10 seeds. If several measures pass,
the one with the highest mean validation AUROC is chosen (fixed before the first run).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from day5_metrics import GRID, MIN_WINS, RES_DIR, SEEDS, fit_knn, nn_info  # noqa: E402

from visionid.data import assert_disjoint, load_faces, open_set_split  # noqa: E402
from visionid.features import PCA  # noqa: E402
from visionid.metrics import MEASURES  # noqa: E402
from visionid.openset import auroc_known_vs_unknown  # noqa: E402
from visionid.preprocessing import preprocess_images  # noqa: E402


def val_auroc(X, y, seed, measure):
    """n_components exactly as in Day 5, then AUROC on validation only."""
    s = open_set_split(y, seed=seed)
    assert_disjoint(s["train"], s["val"], s["test"], s["unknown_val"], s["unknown_test"])
    tr, va, uv = s["train"], s["val"], s["unknown_val"]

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
    dk_v, _ = nn_info(knn, pca, X, va, measure)
    du_v, _ = nn_info(knn, pca, X, uv, measure)
    return int(best_k), auroc_known_vs_unknown(dk_v, du_v)


def main():
    day5_path = RES_DIR / "day5_metrics.json"
    if not day5_path.exists():
        raise SystemExit(f"{day5_path} not found: run scripts/day5_metrics.py first")
    day5 = json.loads(day5_path.read_text(encoding="utf-8"))

    images, y = load_faces()
    X = preprocess_images(images)

    val = {}
    for measure in MEASURES:
        pairs = [val_auroc(X, y, seed, measure) for seed in SEEDS]
        ks = [k for k, _ in pairs]
        old_ks = [r["n_components"] for r in day5["per_seed"][measure]]
        if ks != old_ks:
            raise SystemExit(f"{measure}: n_components differ from day5_metrics.json")
        val[measure] = np.array([a for _, a in pairs])
        print(f"done: {measure}")

    print("\nValidation AUROC, mean +- std over 10 seeds (test never used)")
    base = val["euclidean"]
    out = {}
    for measure in MEASURES:
        a = val[measure]
        wins = int(np.sum(a > base))
        ties = int(np.sum(a == base))
        losses = int(np.sum(a < base))
        chosen = bool(measure != "euclidean" and a.mean() > base.mean() and wins >= MIN_WINS)
        out[measure] = {
            "val_auroc_per_seed": [float(v) for v in a],
            "mean": float(a.mean()),
            "std": float(a.std(ddof=1)),
            "wins_ties_losses_vs_euclidean": [wins, ties, losses],
            "chosen_by_rule_on_validation": chosen,
            "chosen_by_rule_on_test_day5": bool(day5["adopt"].get(measure, False)),
        }
        print(f"  {measure:12s} {a.mean():.4f} +- {a.std(ddof=1):.4f}  "
              f"vs euclidean {wins}/{ties}/{losses}  chosen on val: {chosen}  "
              f"chosen on test (Day 5): {out[measure]['chosen_by_rule_on_test_day5']}")

    passing = [m for m in MEASURES if out[m]["chosen_by_rule_on_validation"]]
    best = max(passing, key=lambda m: out[m]["mean"]) if passing else "euclidean"
    out["_chosen_on_validation"] = best
    print(f"\nChosen on validation: {best}")

    with open(RES_DIR / "day5_val_selection.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved reports/results/day5_val_selection.json")


if __name__ == "__main__":
    main()
