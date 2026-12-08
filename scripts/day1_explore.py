"""Day 1: explore the dataset, verify the splits, and save figures."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")  # save to files, no window needed
import matplotlib.pyplot as plt
import numpy as np

from visionid.data import (load_faces, closed_set_split, open_set_split,
                           assert_disjoint)
from visionid.preprocessing import equalize, preprocess_images

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

images, y = load_faces()
print("images:", images.shape, "| people:", len(np.unique(y)),
      "| images/person:", np.bincount(y).min(), "-", np.bincount(y).max())

# ---- closed-set split ----
cs = closed_set_split(y)
assert_disjoint(cs["train"], cs["val"], cs["test"])
print("\nClosed-set  train/val/test =",
      len(cs["train"]), len(cs["val"]), len(cs["test"]))

# ---- open-set split ----
os_ = open_set_split(y)
assert_disjoint(os_["train"], os_["val"], os_["test"],
                os_["unknown_val"], os_["unknown_test"])
print("Open-set    known people:", len(os_["known_people"]),
      "| unknown people:", len(os_["unknown_people"]))
print("            train/val/test =", len(os_["train"]), len(os_["val"]),
      len(os_["test"]), "| unknown_val/unknown_test =",
      len(os_["unknown_val"]), len(os_["unknown_test"]))
print("\nNo data leakage: all splits are disjoint.")

# ---- Figure 1: one face per person ----
fig, axes = plt.subplots(5, 8, figsize=(12, 8))
for p, ax in enumerate(axes.ravel()):
    ax.imshow(images[np.where(y == p)[0][0]], cmap="gray")
    ax.set_title(f"ID {p}", fontsize=8)
    ax.axis("off")
fig.suptitle("Dataset: one image per person (40 people)")
fig.tight_layout()
fig.savefig(FIG / "01_dataset_overview.png", dpi=120)
plt.close(fig)

# ---- Figure 2: before / after histogram equalization ----
fig, axes = plt.subplots(2, 4, figsize=(10, 5))
for j, i in enumerate([0, 50, 120, 300]):
    axes[0, j].imshow(images[i], cmap="gray", vmin=0, vmax=1)
    axes[0, j].set_title("Original")
    axes[1, j].imshow(equalize(images[i]), cmap="gray", vmin=0, vmax=1)
    axes[1, j].set_title("Equalized")
    axes[0, j].axis("off")
    axes[1, j].axis("off")
fig.tight_layout()
fig.savefig(FIG / "02_preprocessing.png", dpi=120)
plt.close(fig)

# ---- Figure 3: mean face of the training set ----
X_train = preprocess_images(images[cs["train"]])
mean_face = X_train.mean(axis=0).reshape(64, 64)
plt.figure(figsize=(3, 3))
plt.imshow(mean_face, cmap="gray")
plt.title("Mean face (train)")
plt.axis("off")
plt.savefig(FIG / "03_mean_face.png", dpi=120, bbox_inches="tight")
plt.close()

print("\nFigures saved in:", FIG)
