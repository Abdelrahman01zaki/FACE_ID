"""Day 4: open-set face identification on ORL (30 known people, 10 unknown people).

Protocol (no leakage):
  1. PCA is fitted on the 180 TRAIN images of the known people only.
  2. n_components is chosen on the known VALIDATION set (closed-set 1-NN accuracy).
  3. The rejection threshold is chosen on (known val + unknown_val) with the EER rule.
  4. The test set (known test + unknown_test) is used ONCE, with the threshold frozen.
Repeated for 10 seeds; figures are drawn for the first seed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visionid.data import assert_disjoint, load_faces, open_set_split
from visionid.features import PCA
from visionid.knn import KNN
from visionid.openset import (
    auroc_known_vs_unknown,
    choose_threshold,
    open_set_metrics,
    threshold_sweep,
)
from visionid.preprocessing import preprocess_images

SEEDS = list(range(10))
GRID = [10, 20, 30, 40, 60, 80, 100, 120]
FIG_DIR = Path("reports/figures")
RES_DIR = Path("reports/results")
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def nn_info(knn, Z):
    """Nearest-neighbour distance and label for every probe (k = 1)."""
    d, idx = knn.kneighbors(Z, k=1)
    return d[:, 0], knn.y_[idx[:, 0]]


def run_seed(X, y, seed):
    s = open_set_split(y, seed=seed)
    assert_disjoint(s["train"], s["val"], s["test"], s["unknown_val"], s["unknown_test"])
    tr, va, te = s["train"], s["val"], s["test"]
    uv, ut = s["unknown_val"], s["unknown_test"]

    pca = PCA().fit(X[tr])                       # train only

    # 2. choose n_components on known validation (closed-set accuracy, 1-NN)
    best_k, best_acc = None, -1.0
    for k in GRID:
        pca.set_n_components(k)
        knn = KNN(k=1).fit(pca.transform(X[tr]), y[tr])
        acc = float(np.mean(knn.predict(pca.transform(X[va])) == y[va]))
        if acc > best_acc:                       # strict > : ties go to fewer components
            best_k, best_acc = k, acc
    pca.set_n_components(best_k)
    Z = {n: pca.transform(X[i]) for n, i in
         [("tr", tr), ("va", va), ("te", te), ("uv", uv), ("ut", ut)]}
    knn = KNN(k=1).fit(Z["tr"], y[tr])

    # 3. threshold on validation only
    dk_v, pk_v = nn_info(knn, Z["va"])
    du_v, _ = nn_info(knn, Z["uv"])
    thr, sw_val = choose_threshold(y[va], pk_v, dk_v, du_v, rule="eer")

    # 4. test, threshold frozen
    dk_t, pk_t = nn_info(knn, Z["te"])
    du_t, _ = nn_info(knn, Z["ut"])
    m = open_set_metrics(y[te], pk_t, dk_t, du_t, thr)
    m["n_components"] = int(best_k)
    m["closed_set_acc_test"] = float(np.mean(pk_t == y[te]))   # = DIR when FAR = 1
    m["AUROC"] = auroc_known_vs_unknown(dk_t, du_t)
    m["val_EER_point"] = {"FAR": float(np.interp(thr, sw_val["threshold"], sw_val["FAR"])),
                          "FRR": float(np.interp(thr, sw_val["threshold"], sw_val["FRR"]))}
    extra = dict(dk_v=dk_v, du_v=du_v, dk_t=dk_t, du_t=du_t, thr=thr,
                 sw_test=threshold_sweep(y[te], pk_t, dk_t, du_t))
    return m, extra


def make_figures(extra, seed):
    # fig 10: distance distributions with the frozen threshold
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, (dk, du, title) in zip(ax, [(extra["dk_v"], extra["du_v"], "validation"),
                                       (extra["dk_t"], extra["du_t"], "test")], strict=True):
        bins = np.linspace(min(dk.min(), du.min()), max(dk.max(), du.max()), 30)
        a.hist(dk, bins=bins, alpha=0.6, label="known people")
        a.hist(du, bins=bins, alpha=0.6, label="unknown people")
        a.axvline(extra["thr"], color="k", ls="--", label="threshold (chosen on val)")
        a.set_title(f"Nearest-neighbour distance - {title}")
        a.set_xlabel("distance in PCA space")
    ax[0].set_ylabel("number of probes")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_open_set_distances.png", dpi=150)
    plt.close(fig)

    # fig 11: FAR / FRR against the threshold (test data, for illustration only)
    sw = extra["sw_test"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(sw["threshold"], sw["FAR"], label="FAR (unknown accepted)")
    ax.plot(sw["threshold"], sw["FRR"], label="FRR (known rejected)")
    ax.axvline(extra["thr"], color="k", ls="--", label="frozen threshold")
    ax.set_xlabel("threshold")
    ax.set_ylabel("rate")
    ax.set_title(f"FAR / FRR vs threshold (test, seed {seed})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_far_frr_curve.png", dpi=150)
    plt.close(fig)


def main():
    images, y = load_faces()
    X = preprocess_images(images)
    rows = []
    for seed in SEEDS:
        m, extra = run_seed(X, y, seed)
        rows.append(m)
        if seed == SEEDS[0]:
            make_figures(extra, seed)
        print(f"seed {seed}: comps={m['n_components']:3d}  thr={m['threshold']:.3f}  "
              f"DIR={m['DIR']:.3f}  misID={m['misID']:.3f}  FRR={m['FRR']:.3f}  "
              f"FAR={m['FAR']:.3f}  openAcc={m['open_set_acc']:.3f}  AUROC={m['AUROC']:.3f}")

    print("\nMean +- std over", len(SEEDS), "seeds (test, threshold chosen on validation)")
    summary = {}
    for key in ["closed_set_acc_test", "DIR", "misID", "FRR", "FAR", "open_set_acc", "AUROC"]:
        v = np.array([r[key] for r in rows])
        summary[key] = {"mean": float(v.mean()), "std": float(v.std(ddof=1))}
        print(f"  {key:20s} {v.mean():.4f} +- {v.std(ddof=1):.4f}")
    print("  n_components chosen:", [r["n_components"] for r in rows])

    with open(RES_DIR / "day4_openset.json", "w") as f:
        json.dump({"per_seed": rows, "summary": summary}, f, indent=2)
    print("saved reports/results/day4_openset.json and figures 10, 11")


if __name__ == "__main__":
    main()