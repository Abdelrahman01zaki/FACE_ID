import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from visionid import data
from visionid.data import closed_set_split
from visionid.preprocessing import preprocess_images
from visionid.features import PCA
from visionid.knn import KNN

images, y = data.load_faces()
sp = closed_set_split(y)
X = {n: preprocess_images(images[sp[n]]) for n in ("train", "val", "test")}
Y = {n: y[sp[n]] for n in X}

pca = PCA().fit(X["train"])
pca.set_n_components(30)
Ztr, Zte = pca.transform(X["train"]), pca.transform(X["test"])

print("K | mine | sklearn | tied | disagree | disagree_outside_ties")
for k in (1, 3, 5, 7):
    mine = KNN(k).fit(Ztr, Y["train"]).predict(Zte)
    ref = KNeighborsClassifier(k).fit(Ztr, Y["train"])
    theirs = ref.predict(Zte)
    _, idx = ref.kneighbors(Zte)
    tied = np.zeros(len(Zte), dtype=bool)
    for i, row in enumerate(idx):
        counts = np.bincount(Y["train"][row])
        tied[i] = (counts == counts.max()).sum() > 1
    dis = mine != theirs
    print(f"{k} | {np.mean(mine == Y['test'])*100:.2f} | {np.mean(theirs == Y['test'])*100:.2f} "
          f"| {int(tied.sum())} | {int(dis.sum())} | {int((dis & ~tied).sum())}")