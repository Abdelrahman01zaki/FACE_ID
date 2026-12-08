"""Day 4b: K-Means (from scratch) on ORL faces in PCA space.

Clustering is unsupervised: PCA and K-Means see NO labels. The true person ids are used only
afterwards to score the clusters (Purity, Adjusted Rand Index). Because no labels are used for
fitting, all 400 images can be clustered together (this is not the leakage we avoid in the
supervised experiments).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans as SkKMeans

from visionid.data import load_faces
from visionid.evaluation import adjusted_rand_index, purity
from visionid.features import PCA
from visionid.kmeans import KMeans
from visionid.preprocessing import preprocess_images

SEEDS = list(range(10))
K_TRUE = 40
FIG_DIR = Path("reports/figures")
RES_DIR = Path("reports/results")
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def mean_std(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1))}


def main():
    images, y = load_faces()
    X = preprocess_images(images)
    pca = PCA().fit(X)
    results = {}

    # 1) scratch vs sklearn, k = 40, for several PCA sizes
    print("k = 40 clusters, 10 seeds (n_init = 10 each)")
    for nc in [20, 40, 60]:
        pca.set_n_components(nc)
        Z = pca.transform(X)
        rows = []
        for s in SEEDS:
            mine = KMeans(K_TRUE, init="kmeans++", n_init=10, seed=s).fit(Z)
            ref = SkKMeans(K_TRUE, n_init=10, random_state=s).fit(Z)
            rows.append({
                "purity": purity(y, mine.labels_), "ari": adjusted_rand_index(y, mine.labels_),
                "inertia": mine.inertia_, "sk_purity": purity(y, ref.labels_),
                "sk_ari": adjusted_rand_index(y, ref.labels_), "sk_inertia": float(ref.inertia_),
                "agree_ari": adjusted_rand_index(ref.labels_, mine.labels_)})
        results[f"pca{nc}"] = {k: mean_std([r[k] for r in rows]) for k in rows[0]}
        r = results[f"pca{nc}"]
        print(f"  PCA {nc:3d}: scratch purity {r['purity']['mean']:.3f} ARI {r['ari']['mean']:.3f} "
              f"inertia {r['inertia']['mean']:.0f} | sklearn purity {r['sk_purity']['mean']:.3f} "
              f"ARI {r['sk_ari']['mean']:.3f} inertia {r['sk_inertia']['mean']:.0f} | "
              f"ARI(scratch vs sklearn) {r['agree_ari']['mean']:.3f}")

    # 2) init comparison with a single start (n_init = 1): random vs k-means++
    pca.set_n_components(40)
    Z = pca.transform(X)
    print("\nInitialisation, n_init = 1, PCA 40, k = 40 (mean over 10 seeds)")
    for init in ["random", "kmeans++"]:
        km = [KMeans(K_TRUE, init=init, n_init=1, seed=s).fit(Z) for s in SEEDS]
        results[f"init_{init}"] = {
            "inertia": mean_std([m.inertia_ for m in km]),
            "iterations": mean_std([m.n_iter_ for m in km]),
            "ari": mean_std([adjusted_rand_index(y, m.labels_) for m in km])}
        r = results[f"init_{init}"]
        print(f"  {init:9s} inertia {r['inertia']['mean']:.0f} +- {r['inertia']['std']:.0f}  "
              f"iterations {r['iterations']['mean']:.1f}  ARI {r['ari']['mean']:.3f}")

    # 3) sweep over k (PCA 40, seed 0)
    ks = [5, 10, 20, 30, 40, 50, 60]
    sweep = {"k": ks, "inertia": [], "purity": [], "ari": []}
    for k in ks:
        km = KMeans(k, init="kmeans++", n_init=10, seed=0).fit(Z)
        sweep["inertia"].append(km.inertia_)
        sweep["purity"].append(purity(y, km.labels_))
        sweep["ari"].append(adjusted_rand_index(y, km.labels_))
    results["k_sweep"] = sweep
    print("\nk sweep (PCA 40, seed 0): k, inertia, purity, ARI")
    for i, k in enumerate(ks):
        print(f"  {k:3d}  {sweep['inertia'][i]:9.0f}  {sweep['purity'][i]:.3f}  {sweep['ari'][i]:.3f}")

    # figure 12: elbow + external scores
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ks, sweep["inertia"], "o-")
    ax[0].axvline(K_TRUE, color="k", ls="--", label="true number of people (40)")
    ax[0].set_xlabel("k"); ax[0].set_ylabel("inertia (within-cluster SSE)")
    ax[0].set_title("Elbow curve"); ax[0].legend()
    ax[1].plot(ks, sweep["purity"], "o-", label="purity")
    ax[1].plot(ks, sweep["ari"], "s-", label="ARI")
    ax[1].axvline(K_TRUE, color="k", ls="--")
    ax[1].set_xlabel("k"); ax[1].set_title("Agreement with true identities"); ax[1].legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "12_kmeans_k_sweep.png", dpi=150); plt.close(fig)

    # figure 13: members of 6 clusters (seed 0, k = 40)
    km = KMeans(K_TRUE, init="kmeans++", n_init=10, seed=0).fit(Z)
    sizes = np.bincount(km.labels_, minlength=K_TRUE)
    chosen = np.argsort(-sizes)[:3].tolist() + np.argsort(sizes)[:3].tolist()
    fig, axes = plt.subplots(6, 10, figsize=(12, 7.5))
    for r_i, c in enumerate(chosen):
        idx = np.where(km.labels_ == c)[0][:10]
        for j in range(10):
            a = axes[r_i, j]; a.axis("off")
            if j < len(idx):
                a.imshow(images[idx[j]], cmap="gray")
                label = f"p{y[idx[j]]}"
                if j == 0:
                    label = f"cluster {c} (n={sizes[c]})\n{label}"
                a.set_title(label, fontsize=7)
    fig.suptitle("Largest 3 and smallest 3 clusters (title = true person id)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "13_kmeans_clusters.png", dpi=130); plt.close(fig)

    with open(RES_DIR / "day4_kmeans.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved reports/results/day4_kmeans.json and figures 12, 13")


if __name__ == "__main__":
    main()