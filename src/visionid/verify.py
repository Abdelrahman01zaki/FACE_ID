"""Single-person verification on webcam crops (pure NumPy, no camera, no OpenCV).

Score of a probe = distance to the nearest gallery crop in PCA space, under one distance measure.
Smaller = more likely the enrolled person. Rules follow reports/webcam_protocol.md:
  - candidate A: PCA fitted on the ORL known-train images
  - candidate B: PCA fitted on the ORL known-train images plus the gallery crops
  - n_components and the candidate are chosen by AUROC (genuine vs impostor) on the validation session
  - if several choices are within TIE of the best AUROC: smaller n_components, then A before B
  - threshold: EER rule on the validation session
"""

from typing import Any

import numpy as np

from visionid.features import PCA
from visionid.knn import KNN
from visionid.metrics import embed
from visionid.openset import auroc_known_vs_unknown, choose_threshold, open_set_metrics

GRID = (10, 20, 30, 40, 60, 80, 100, 120)
CANDIDATES = ("A", "B")
TIE = 0.005


def fit_pca(candidate: str, orl_train: np.ndarray, gallery: np.ndarray) -> PCA:
    """Fit PCA for candidate A (ORL train) or B (ORL train + gallery crops)."""
    if candidate == "A":
        fit_set = orl_train
    elif candidate == "B":
        fit_set = np.vstack([orl_train, gallery])
    else:
        raise ValueError(f"candidate must be one of {CANDIDATES}, got {candidate!r}")
    return PCA().fit(fit_set)


def nn_scores(
    pca: PCA, n_components: int, gallery: np.ndarray, probes: np.ndarray, measure: str
) -> np.ndarray:
    """Distance from every probe to its nearest gallery crop, under `measure`."""
    pca.set_n_components(n_components)
    variance = pca.explained_variance_
    g, metric = embed(pca.transform(gallery), measure, variance)
    p, _ = embed(pca.transform(probes), measure, variance)
    knn = KNN(k=1, metric=metric).fit(g, np.zeros(len(g), dtype=int))
    distances, _ = knn.kneighbors(p, k=1)
    return np.asarray(distances[:, 0])


def pick_config(table: dict[tuple[str, int], float]) -> tuple[str, int]:
    """Best AUROC; among choices within TIE of the best take the smaller n, then A before B."""
    best = max(table.values())
    near = [key for key, value in table.items() if best - value < TIE]
    return min(near, key=lambda key: (key[1], key[0]))


def _summary(d: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(d)),
        "median": float(np.median(d)),
        "max": float(np.max(d)),
    }


def select_config(
    orl_train: np.ndarray,
    gallery: np.ndarray,
    genuine: np.ndarray,
    impostors: np.ndarray,
    measure: str,
    grid: tuple[int, ...] = GRID,
) -> dict[str, Any]:
    """Choose candidate and n_components by AUROC, then the EER threshold, on validation data."""
    pcas = {c: fit_pca(c, orl_train, gallery) for c in CANDIDATES}
    table: dict[tuple[str, int], float] = {}
    for cand in CANDIDATES:
        for n in grid:
            dg = nn_scores(pcas[cand], n, gallery, genuine, measure)
            di = nn_scores(pcas[cand], n, gallery, impostors, measure)
            table[(cand, n)] = auroc_known_vs_unknown(dg, di)
    cand, n = pick_config(table)
    dg = nn_scores(pcas[cand], n, gallery, genuine, measure)
    di = nn_scores(pcas[cand], n, gallery, impostors, measure)
    ones = np.ones(len(dg), dtype=int)
    threshold, _ = choose_threshold(ones, ones, dg, di, rule="eer")
    m = open_set_metrics(ones, ones, dg, di, threshold)
    return {
        "measure": measure,
        "candidate": cand,
        "n_components": int(n),
        "threshold": float(threshold),
        "val_AUROC": float(table[(cand, n)]),
        "val_FRR": float(m["FRR"]),
        "val_FAR": float(m["FAR"]),
        "grid_AUROC": {f"{c}-{k}": float(v) for (c, k), v in table.items()},
    }


def evaluate(
    config: dict[str, Any],
    orl_train: np.ndarray,
    gallery: np.ndarray,
    genuine: np.ndarray,
    impostors: np.ndarray,
) -> dict[str, Any]:
    """Apply frozen choices (candidate, n_components, threshold) to test data."""
    pca = fit_pca(config["candidate"], orl_train, gallery)
    dg = nn_scores(pca, config["n_components"], gallery, genuine, config["measure"])
    di = nn_scores(pca, config["n_components"], gallery, impostors, config["measure"])
    ones = np.ones(len(dg), dtype=int)
    m = open_set_metrics(ones, ones, dg, di, config["threshold"])
    return {
        "measure": config["measure"],
        "candidate": config["candidate"],
        "n_components": config["n_components"],
        "threshold": config["threshold"],
        "FRR": float(m["FRR"]),
        "FAR": float(m["FAR"]),
        "AUROC": float(auroc_known_vs_unknown(dg, di)),
        "n_genuine": int(len(dg)),
        "n_impostor": int(len(di)),
        "genuine_distance": _summary(dg),
        "impostor_distance": _summary(di),
    }


def calibrate_deployment(
    config: dict[str, Any],
    orl_train: np.ndarray,
    gallery: np.ndarray,
    genuine: np.ndarray,
    impostors: np.ndarray,
) -> dict[str, Any]:
    """Deployment threshold (protocol Amendments 2 and 4): EER rule on the given genuine and
    impostor probes, with the frozen candidate, n_components and measure. No margin is added.

    The FRR/FAR returned are measured on the SAME data used to set the threshold, so they are
    not an accuracy estimate.
    """
    pca = fit_pca(config["candidate"], orl_train, gallery)
    dg = nn_scores(pca, config["n_components"], gallery, genuine, config["measure"])
    di = nn_scores(pca, config["n_components"], gallery, impostors, config["measure"])
    ones = np.ones(len(dg), dtype=int)
    threshold, _ = choose_threshold(ones, ones, dg, di, rule="eer")
    m = open_set_metrics(ones, ones, dg, di, threshold)
    return {
        "measure": config["measure"],
        "candidate": config["candidate"],
        "n_components": int(config["n_components"]),
        "threshold": float(threshold),
        "calib_FRR": float(m["FRR"]),
        "calib_FAR": float(m["FAR"]),
        "margin_to_nearest_impostor": float(np.min(di) - threshold),
        "n_genuine": int(len(dg)),
        "n_impostor": int(len(di)),
        "genuine_distance": _summary(dg),
        "impostor_distance": _summary(di),
    }
