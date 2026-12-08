"""Day 2: PCA (Eigenfaces) + KNN, both implemented from scratch.

Rules that keep the experiment honest:
  * PCA is fitted on the TRAIN set only (never on val/test).
  * Hyper-parameters (number of components, K) are chosen on the VALIDATION set only.
  * The TEST set is used once, at the end, for the final number.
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
from sklearn.decomposition import PCA as SkPCA
from sklearn.neighbors import KNeighborsClassifier

from visionid import data
from visionid.data import assert_disjoint, closed_set_split
from visionid.features import PCA
from visionid.knn import KNN
from visionid.preprocessing import preprocess_images

FIG = ROOT / "reports" / "figures"
RES = ROOT / "reports" / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

NC_GRID = [5, 10, 20, 30, 40, 50, 75, 100, 150, 200]
K_GRID = [1, 3, 5, 7]

# ------------------------------------------------------------------ data
images, y = data.load_faces()
sp = closed_set_split(y)
assert_disjoint(sp["train"], sp["val"], sp["test"])
X = {n: preprocess_images(images[sp[n]]) for n in ("train", "val", "test")}
Y = {n: y[sp[n]] for n in ("train", "val", "test")}
print("train/val/test:", {n: X[n].shape for n in X})

# ------------------------------------------------------------------ PCA
pca = PCA().fit(X["train"])  # fitted on TRAIN only
print("\n== PCA (from scratch) ==")
for r in (0.90, 0.95, 0.99):
    print(f"components for {int(r*100)}% variance: {pca.n_components_for_variance(r)}")

sk = SkPCA(n_components=50, svd_solver="full").fit(X["train"])
diff = np.max(np.abs(sk.explained_variance_ratio_ - pca.all_ratio_[:50]))
print(f"max |difference| vs sklearn PCA (explained variance ratio): {diff:.2e}")

# --- figure: mean face + eigenfaces
fig, axes = plt.subplots(3, 6, figsize=(11, 6))
axes[0, 0].imshow(pca.mean_.reshape(64, 64), cmap="gray"); axes[0, 0].set_title("Mean face")
for i in range(17):
    ax = axes.ravel()[i + 1]
    ax.imshow(pca.all_components_[i].reshape(64, 64), cmap="gray")
    ax.set_title(f"Eigenface {i+1}", fontsize=8)
for ax in axes.ravel():
    ax.axis("off")
fig.suptitle("Mean face and the first 17 eigenfaces (train set)")
fig.tight_layout(); fig.savefig(FIG / "04_eigenfaces.png", dpi=120); plt.close(fig)

# --- figure: cumulative explained variance
cum = np.cumsum(pca.all_ratio_)
plt.figure(figsize=(7, 4))
plt.plot(np.arange(1, len(cum) + 1), cum * 100)
for r in (0.90, 0.95, 0.99):
    k = pca.n_components_for_variance(r)
    plt.axhline(r * 100, ls="--", c="gray", lw=0.8)
    plt.scatter([k], [r * 100], c="red", zorder=3)
    plt.annotate(f"{int(r*100)}% -> {k}", (k, r * 100), textcoords="offset points", xytext=(8, -12))
plt.xlabel("Number of components"); plt.ylabel("Cumulative explained variance (%)")
plt.title("PCA: how many components do we need?"); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(FIG / "05_cumulative_variance.png", dpi=120); plt.close()

# --- figure: reconstruction of one test face with k components
face = X["test"][0]
ks = [5, 20, 50, 100, 200]
fig, axes = plt.subplots(1, len(ks) + 1, figsize=(12, 2.6))
axes[0].imshow(face.reshape(64, 64), cmap="gray"); axes[0].set_title("Original")
for ax, k in zip(axes[1:], ks, strict=True):
    pca.set_n_components(k)
    rec = pca.inverse_transform(pca.transform(face[None]))[0]
    ax.imshow(rec.reshape(64, 64), cmap="gray"); ax.set_title(f"k = {k}")
for ax in axes:
    ax.axis("off")
fig.suptitle("Reconstruction of an unseen face from k eigenfaces", y=1.05)
fig.savefig(FIG / "06_reconstruction.png", dpi=120, bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ grid search on VALIDATION
print("\n== Grid search on the VALIDATION set (Euclidean) ==")
acc = np.zeros((len(NC_GRID), len(K_GRID)))
for i, nc in enumerate(NC_GRID):
    pca.set_n_components(nc)
    Ztr, Zva = pca.transform(X["train"]), pca.transform(X["val"])
    knn = KNN().fit(Ztr, Y["train"])
    for j, k in enumerate(K_GRID):
        acc[i, j] = knn.score(Zva, Y["val"], k)

print("components | " + " | ".join(f"K={k}" for k in K_GRID))
for i, nc in enumerate(NC_GRID):
    print(f"{nc:>10} | " + " | ".join(f"{a*100:5.1f}" for a in acc[i]))

plt.figure(figsize=(7, 4))
for j, k in enumerate(K_GRID):
    plt.plot(NC_GRID, acc[:, j] * 100, marker="o", label=f"K = {k}")
plt.xlabel("Number of PCA components"); plt.ylabel("Validation accuracy (%)")
plt.title("KNN accuracy vs PCA size and K"); plt.grid(alpha=0.3); plt.legend()
plt.tight_layout(); plt.savefig(FIG / "07_validation_grid.png", dpi=120); plt.close()

# best = highest val accuracy; ties -> fewer components, then smaller K
cands = [(-acc[i, j], NC_GRID[i], K_GRID[j]) for i in range(len(NC_GRID)) for j in range(len(K_GRID))]
neg, best_nc, best_k = sorted(cands)[0]
best_val = -neg
print(f"\nBest on validation: components={best_nc}, K={best_k}, accuracy={best_val*100:.2f}%")

# ------------------------------------------------------------------ final TEST (used once)
pca.set_n_components(best_nc)
Ztr, Zva, Zte = (pca.transform(X[n]) for n in ("train", "val", "test"))
knn = KNN(best_k).fit(Ztr, Y["train"])
pred = knn.predict(Zte)
test_acc = float(np.mean(pred == Y["test"]))
print(f"TEST accuracy (PCA {best_nc} + KNN K={best_k}, from scratch): {test_acc*100:.2f}%")

# ------------------------------------------------------------------ comparison with scikit-learn
ref = KNeighborsClassifier(best_k).fit(Ztr, Y["train"])
ref_pred = ref.predict(Zte)
agree = float(np.mean(pred == ref_pred))
print(f"sklearn KNN on the same features: accuracy={np.mean(ref_pred == Y['test'])*100:.2f}% "
      f"| agreement with my KNN = {agree*100:.1f}%")
print("(any disagreement comes only from tie-breaking: mine = nearest neighbour, sklearn = smallest label)")

# ------------------------------------------------------------------ extra comparisons (informational)
t0 = time.perf_counter(); raw = KNN(best_k).fit(X["train"], Y["train"]); raw_pred = raw.predict(X["test"])
t_raw = time.perf_counter() - t0
t0 = time.perf_counter(); knn.predict(Zte); t_pca = time.perf_counter() - t0
raw_acc = float(np.mean(raw_pred == Y["test"]))
print(f"\nKNN on raw pixels (4096 dims): test acc={raw_acc*100:.2f}%  time={t_raw*1000:.1f} ms")
print(f"KNN on PCA features ({best_nc} dims): test acc={test_acc*100:.2f}%  time={t_pca*1000:.1f} ms")

man = KNN(best_k, "manhattan").fit(Ztr, Y["train"]).score(Zva, Y["val"])
print(f"Manhattan distance on VALIDATION: {man*100:.2f}%  (Euclidean: {best_val*100:.2f}%)")

# ------------------------------------------------------------------ error analysis figure
wrong = np.where(pred != Y["test"])[0][:6]
if len(wrong):
    fig, axes = plt.subplots(3, len(wrong), figsize=(2.2 * len(wrong), 6.6), squeeze=False)
    for c, w in enumerate(wrong):
        true_p, pred_p = Y["test"][w], pred[w]
        axes[0, c].imshow(images[sp["test"][w]], cmap="gray"); axes[0, c].set_title(f"Test: person {true_p}", fontsize=9)
        axes[1, c].imshow(images[sp["train"][np.where(Y["train"] == true_p)[0][0]]], cmap="gray"); axes[1, c].set_title("True person (train)", fontsize=9)
        axes[2, c].imshow(images[sp["train"][np.where(Y["train"] == pred_p)[0][0]]], cmap="gray"); axes[2, c].set_title(f"Predicted: {pred_p}", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout(); fig.savefig(FIG / "08_errors.png", dpi=120); plt.close(fig)
print(f"misclassified test images: {int(np.sum(pred != Y['test']))} / {len(pred)}")

json.dump({"best_components": int(best_nc), "best_k": int(best_k),
           "val_accuracy": best_val, "test_accuracy": test_acc,
           "sklearn_agreement": agree, "raw_pixels_test_accuracy": raw_acc,
           "variance_components": {str(int(r*100)): pca.n_components_for_variance(r) for r in (0.9, 0.95, 0.99)},
           "grid": {"components": NC_GRID, "k": K_GRID, "val_accuracy": acc.tolist()}},
          open(RES / "day2_results.json", "w"), indent=2)
print("\nSaved figures in", FIG, "and results in", RES)