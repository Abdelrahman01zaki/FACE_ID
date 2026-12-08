"""Open-set identification: accept a probe as a known person, or reject it as "Unknown".

Decision rule (Lecture 8 idea: KNN is distance based):
    d = distance from the probe to its nearest TRAIN face
    if d <= threshold -> accept, give it the KNN label
    else              -> reject, label = UNKNOWN

The functions here are pure NumPy and do not depend on how the distances were computed,
so they can be tested on tiny hand-made arrays.

Definitions used in this project (probes = test faces):
    FAR  (false accept rate)  = unknown probes that were ACCEPTED   / all unknown probes
    FRR  (false reject rate)  = known probes that were REJECTED     / all known probes
    DIR  (detect & identify)  = known probes ACCEPTED with the RIGHT name / all known probes
    misID rate                = known probes ACCEPTED with a WRONG name   / all known probes
    open-set accuracy         = (known accepted+correct  +  unknown rejected) / all probes
Note: DIR + misID + FRR = 1 for the known probes.
"""
import numpy as np

UNKNOWN = -1


def open_set_predict(labels, distances, threshold, unknown=UNKNOWN):
    """Replace the label by `unknown` wherever the distance is larger than the threshold."""
    labels = np.asarray(labels)
    distances = np.asarray(distances, dtype=float)
    return np.where(distances <= threshold, labels, unknown)


def open_set_metrics(y_known, pred_known, d_known, d_unknown, threshold):
    """All open-set numbers for ONE threshold.

    y_known    true labels of the known probes
    pred_known closed-set KNN labels of the known probes (before rejection)
    d_known    nearest-neighbour distances of the known probes
    d_unknown  nearest-neighbour distances of the unknown probes
    """
    y_known = np.asarray(y_known)
    pred_known = np.asarray(pred_known)
    d_known = np.asarray(d_known, dtype=float)
    d_unknown = np.asarray(d_unknown, dtype=float)

    acc_known = d_known <= threshold
    correct = pred_known == y_known
    n_k, n_u = len(d_known), len(d_unknown)

    far = float(np.mean(d_unknown <= threshold))
    frr = float(np.mean(~acc_known))
    dir_ = float(np.mean(acc_known & correct))
    misid = float(np.mean(acc_known & ~correct))
    n_good = int(np.sum(acc_known & correct)) + int(np.sum(d_unknown > threshold))
    return {
        "threshold": float(threshold),
        "FAR": far,
        "FRR": frr,
        "DIR": dir_,
        "misID": misid,
        "open_set_acc": n_good / (n_k + n_u),
        "unknown_rejection_rate": 1.0 - far,
    }


def threshold_sweep(y_known, pred_known, d_known, d_unknown):
    """Evaluate every useful threshold (each observed distance, plus one below all of them).

    Returns a dict of arrays sorted by threshold (increasing):
    small threshold -> reject almost everything (FAR=0, FRR=1)
    large threshold -> accept everything       (FAR=1, FRR=0)
    """
    d_all = np.concatenate([np.asarray(d_known, float), np.asarray(d_unknown, float)])
    cand = np.unique(d_all)
    cand = np.concatenate([[cand[0] - 1e-9], cand])
    rows = [open_set_metrics(y_known, pred_known, d_known, d_unknown, t) for t in cand]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def choose_threshold(y_known, pred_known, d_known, d_unknown, rule="eer"):
    """Pick the threshold on VALIDATION data only.

    rule="eer"     : threshold where FAR and FRR are closest (Equal Error Rate)
    rule="max_acc" : threshold with the highest open-set accuracy
    Ties are broken towards the SMALLER threshold (the safer, stricter one).
    """
    sw = threshold_sweep(y_known, pred_known, d_known, d_unknown)
    if rule == "eer":
        gap = np.abs(sw["FAR"] - sw["FRR"])
        worst = np.maximum(sw["FAR"], sw["FRR"])
        i = np.lexsort((sw["threshold"], worst, gap))[0]
    elif rule == "max_acc":
        i = np.lexsort((sw["threshold"], -sw["open_set_acc"]))[0]
    else:
        raise ValueError("rule must be 'eer' or 'max_acc'")
    return float(sw["threshold"][i]), sw


def auroc_known_vs_unknown(d_known, d_unknown):
    """Threshold-free score: probability that a random known probe is CLOSER than a random
    unknown probe (ties count 1/2). 1.0 = perfect separation, 0.5 = guessing."""
    dk = np.asarray(d_known, float)[:, None]
    du = np.asarray(d_unknown, float)[None, :]
    return float(np.mean((dk < du) + 0.5 * (dk == du)))