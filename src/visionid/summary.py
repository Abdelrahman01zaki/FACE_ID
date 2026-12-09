"""Build the results summary (Markdown) from the committed JSON files in reports/results/.

Pure functions, no file access: `build_summary` takes {file stem: parsed json} and returns text,
so every number in the README traces back to one json key and nothing is typed by hand.
The fixed sentences (what a table means and what it does NOT mean) live here on purpose,
right next to the numbers they qualify.
"""

from math import sqrt
from typing import Any

REQUIRED = (
    "day2_results",
    "day3_results",
    "day4_openset",
    "day4_kmeans",
    "day5_metrics",
    "day5_val_selection",
    "webcam_selection",
    "webcam_test",
    "webcam_deployment",
    "detection_counts",
)

Results = dict[str, dict[str, Any]]


def pct(x: float, nd: int = 1) -> str:
    """Fraction -> percentage string, e.g. 0.8875 -> '88.8'."""
    return f"{x * 100:.{nd}f}"


def pm(d: dict[str, float], nd: int = 1) -> str:
    """'mean ± std' in percent from {'mean': .., 'std': ..}."""
    return f"{d['mean'] * 100:.{nd}f} ± {d['std'] * 100:.{nd}f}"


def pm_raw(d: dict[str, float], nd: int = 3) -> str:
    """'mean ± std' without the percent scaling (AUROC, ARI)."""
    return f"{d['mean']:.{nd}f} ± {d['std']:.{nd}f}"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes out of n (default 95 %)."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError("need n > 0 and 0 <= k <= n")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(f"row has {len(row)} cells, header has {len(headers)}")
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _day2(r: Results) -> str:
    d = r["day2_results"]
    vc = d["variance_components"]
    rows = [
        ["PCA components (chosen on validation)", str(d["best_components"])],
        ["K (chosen on validation)", str(d["best_k"])],
        ["Validation accuracy", pct(d["val_accuracy"]) + " %"],
        ["Test accuracy (used once)", pct(d["test_accuracy"]) + " %"],
        ["Test accuracy, raw pixels (4096 dims)", pct(d["raw_pixels_test_accuracy"]) + " %"],
        ["Agreement with scikit-learn KNN", pct(d["sklearn_agreement"], 0) + " %"],
        ["Components for 90 / 95 / 99 % variance", f"{vc['90']} / {vc['95']} / {vc['99']}"],
    ]
    return (
        "## 1. PCA + KNN on one split (Day 2)\n\n"
        + md_table(["Item", "Value"], rows)
        + "\n\nLabel: **[ORL test]**. Source: `day2_results.json`. One split has only 80 test "
        "images (one image = 1.25 points), so section 2 repeats the experiment over several "
        "splits. Differences from scikit-learn KNN come from tie-breaking only."
    )


def _classifiers(r: Results) -> str:
    d = r["day3_results"]
    rows = []
    for name, m in d["summary"].items():
        rows.append([
            name,
            pm(m["test_acc"]),
            pm(m["train_acc"]),
            pm(m["f1"]),
            f"{m['fit_ms']['mean']:.2f}",
            f"{m['predict_ms']['mean']:.2f}",
        ])
    return (
        "## 2. Closed-set classifiers on the same PCA features (Day 3)\n\n"
        + md_table(
            ["Model", "Test acc % (mean ± std)", "Train acc %", "Macro F1 %", "Fit ms", "Predict ms"],
            rows,
        )
        + f"\n\nLabel: **[ORL test]**. Source: `day3_results.json`, {len(d['seeds'])} random "
        "6/2/2 splits. PCA is fitted on train only; the PCA size and the model setting are chosen "
        "on validation; test is used once per split. Train accuracy near 100 % with a much lower "
        "test accuracy is overfitting (Decision Tree). The splits share the same 400 images, so "
        "they are not independent samples."
    )


def _openset(r: Results) -> str:
    s = r["day4_openset"]["summary"]
    rows = [
        ["Closed-set accuracy (no rejection)", pm(s["closed_set_acc_test"])],
        ["DIR (accepted with the right name)", pm(s["DIR"])],
        ["misID (accepted with a wrong name)", pm(s["misID"])],
        ["FRR (known person rejected)", pm(s["FRR"])],
        ["FAR (unknown person accepted)", pm(s["FAR"])],
        ["Open-set accuracy", pm(s["open_set_acc"])],
        ["AUROC (known vs unknown distance)", pm_raw(s["AUROC"])],
    ]
    return (
        "## 3. Open-set identification, Euclidean 1-NN (Day 4)\n\n"
        + md_table(["Metric (test, %)", "Mean ± std"], rows)
        + "\n\nLabel: **[ORL test]**. Source: `day4_openset.json`. 30 known people, 10 unknown "
        "people (5 for choosing the threshold, 5 for the final test). The EER threshold is "
        "chosen on validation and frozen before the test. DIR + misID + FRR = 100 % for the known "
        "probes. FAR varies strongly between seeds because each unknown set has only 5 people. "
        "Open-set accuracy depends on the 60:50 known:unknown ratio of the test set, so prefer "
        "DIR, FAR and AUROC."
    )


def _measures(r: Results) -> str:
    d = r["day5_metrics"]
    adopt = d["adopt"]
    rows = []
    for name, m in d["summary"].items():
        verdict = "baseline" if name not in adopt else ("adopted" if adopt[name] else "not adopted")
        rows.append([
            name,
            pm_raw(m["AUROC"]),
            pm(m["DIR"]),
            pm(m["FRR"]),
            pm(m["FAR"]),
            pm(m["closed_set_acc_test"]),
            verdict,
        ])
    return (
        "## 4. Distance measures for open-set rejection (Day 5)\n\n"
        + md_table(
            ["Measure", "AUROC", "DIR %", "FRR %", "FAR %", "Closed-set acc %", "Decision"], rows
        )
        + "\n\nLabel: **[ORL test]**. Source: `day5_metrics.json`, 10 seeds. Five measures were "
        "compared on the same ORL test data, so the numbers of the winner are optimistic "
        "(multiple comparisons). The seeds reuse the same 400 images."
        + _val_selection(r)
    )


def _val_selection(r: Results) -> str:
    d = r["day5_val_selection"]
    rows = []
    for name, m in d.items():
        if name.startswith("_"):
            continue
        w, t, lo = m["wins_ties_losses_vs_euclidean"]
        rows.append([
            name,
            pm_raw({"mean": m["mean"], "std": m["std"]}, 4),
            f"{w}/{t}/{lo}",
            "chosen" if m["chosen_by_rule_on_validation"] else "-",
        ])
    return (
        "\n\n### 4.1 Post-hoc check: the same rule on validation only\n\n"
        + md_table(["Measure", "Validation AUROC", "Wins/ties/losses vs euclidean", "Rule"], rows)
        + "\n\nLabel: **[ORL validation, post-hoc]**. Source: `day5_val_selection.json`. "
        "The rule (higher mean AUROC and at least 8/10 seed wins) was first applied on the test "
        "data, which makes that choice optimistic. This check repeats it on validation AUROC only "
        "and never reads test. It is post-hoc because the test result was already known. "
        "Small gaps between single measures are probably noise."
    )


def _kmeans(r: Results) -> str:
    d = r["day4_kmeans"]
    pca_keys = sorted((k for k in d if k.startswith("pca")), key=lambda k: int(k[3:]))
    rows = []
    for k in pca_keys:
        m = d[k]
        rows.append([
            k[3:],
            pm_raw(m["purity"]),
            pm_raw(m["sk_purity"]),
            pm_raw(m["ari"]),
            pm_raw(m["sk_ari"]),
            pm_raw(m["agree_ari"]),
        ])
    init_rows = []
    for name in ("random", "kmeans++"):
        m = d[f"init_{name}"]
        init_rows.append([
            name,
            f"{m['inertia']['mean']:.0f} ± {m['inertia']['std']:.0f}",
            f"{m['iterations']['mean']:.1f}",
            pm_raw(m["ari"]),
        ])
    sw = d["k_sweep"]
    sweep_rows = [
        [str(k), f"{i:.0f}", f"{p:.3f}", f"{a:.3f}"]
        for k, i, p, a in zip(sw["k"], sw["inertia"], sw["purity"], sw["ari"], strict=True)
    ]
    return (
        "## 5. K-Means on faces (Day 4)\n\n"
        "k = 40 clusters, 10 seeds, n_init = 10. Columns: PCA size, purity and ARI of our "
        "implementation and of scikit-learn, and the ARI between the two clusterings.\n\n"
        + md_table(
            ["PCA dims", "Purity (ours)", "Purity (sklearn)", "ARI (ours)", "ARI (sklearn)",
             "ARI ours vs sklearn"],
            rows,
        )
        + "\n\nInitialisation with a single start (PCA 40, k = 40):\n\n"
        + md_table(["Init", "Inertia", "Iterations", "ARI"], init_rows)
        + "\n\nSweep over k (PCA 40, seed 0):\n\n"
        + md_table(["k", "Inertia", "Purity", "ARI"], sweep_rows)
        + "\n\nLabel: **[ORL, unsupervised]**. Source: `day4_kmeans.json`. PCA and K-Means see no "
        "labels; the person ids are used only to score the clusters, so all 400 images are used. "
        "Purity grows with k by construction (more clusters are purer), so ARI is the fairer "
        "score. The two implementations are not expected to match exactly: initialisations differ."
    )


def _grid_note(name: str, cfg: dict[str, Any]) -> str:
    vals = list(cfg["grid_AUROC"].values())
    top = max(vals)
    if all(v == top for v in vals):
        return (
            f"{name}: all {len(vals)} grid values have AUROC {top:.3f}, so the configuration was "
            "fixed by the tie rule alone."
        )
    return f"{name}: grid AUROC ranges from {min(vals):.3f} to {top:.3f}."


def _webcam(r: Results) -> str:
    sel = r["webcam_selection"]
    test = r["webcam_test"]
    dep = r["webcam_deployment"]

    sel_rows = []
    notes = []
    for name, c in sel["configs"].items():
        sel_rows.append([
            name, c["candidate"], str(c["n_components"]), f"{c['threshold']:.4f}",
            f"{c['val_AUROC']:.3f}",
        ])
        notes.append(_grid_note(name, c))

    test_rows = []
    wil = ""
    for name, t in test["results"].items():
        n_gen = int(t["n_genuine"])
        k_rej = round(t["FRR"] * n_gen)
        g, i = t["genuine_distance"], t["impostor_distance"]
        test_rows.append([
            name,
            f"{pct(t['FRR'])} % ({k_rej}/{n_gen})",
            f"{pct(t['FAR'])} %",
            f"{t['AUROC']:.3f}",
            f"{g['median']:.3f} [{g['min']:.3f}, {g['max']:.3f}]",
            f"{i['median']:.3f} [{i['min']:.3f}, {i['max']:.3f}]",
        ])
        if name == sel["primary"]:
            lo, hi = wilson(k_rej, n_gen)
            wil = (
                f"Primary measure ({name}): FRR = {k_rej}/{n_gen}, Wilson 95 % interval "
                f"{pct(lo)} % to {pct(hi)} % (this assumes independent crops, which they are not)."
            )

    gd, idd = dep["genuine_distance"], dep["impostor_distance"]
    dep_rows = [
        ["Measure / candidate / components", f"{dep['measure']} / {dep['candidate']} / {dep['n_components']}"],
        ["Deployment threshold", f"{dep['threshold']:.4f}"],
        ["Genuine distance, median [min, max]", f"{gd['median']:.3f} [{gd['min']:.3f}, {gd['max']:.3f}]"],
        ["Impostor distance, median [min, max]", f"{idd['median']:.3f} [{idd['min']:.3f}, {idd['max']:.3f}]"],
        ["Margin to the nearest ORL impostor", f"{dep['margin_to_nearest_impostor']:.3f}"],
        ["Calibration FRR / FAR on the same data", f"{pct(dep['calib_FRR'])} % / {pct(dep['calib_FAR'])} %"],
        ["Genuine / impostor samples", f"{dep['n_genuine']} / {dep['n_impostor']}"],
    ]

    dc = r["detection_counts"]
    det_rows = [
        [s, str(c["frames_seen"]), str(c["zero_face"]), str(c["multi_face"]), str(c["crops_saved"])]
        for s, c in dc["enroll"].items()
    ]
    run = dc["demo_run"]
    cam = dc["camera_check"]

    return (
        "## 6. Webcam verification of one person (pseudonym " + sel["pid"] + ")\n\n"
        "### 6.1 Selection (validation session)\n\n"
        + md_table(["Measure", "Candidate", "PCA dims", "Threshold", "Val AUROC"], sel_rows)
        + "\n\n" + " ".join(notes)
        + "\n\n### 6.2 Frozen test on the held-out session\n\n"
        + md_table(
            ["Measure", "FRR", "FAR", "AUROC", "Genuine distance median [min, max]",
             "Impostor distance median [min, max]"],
            test_rows,
        )
        + "\n\n" + wil
        + "\n\nLabel: **[webcam test, one person]**. Source: `webcam_test.json`. The impostors are "
        "ORL faces from another camera and lighting, so FAR and AUROC do NOT show that the system "
        "separates identities; only the FRR and the genuine distances are informative."
        "\n\n### 6.3 Deployment threshold\n\n"
        + md_table(["Item", "Value"], dep_rows)
        + "\n\nLabel: **[calibration only, NOT an accuracy]**. Source: `webcam_deployment.json`. "
        "The threshold was computed on data that includes the test session, so these rates are "
        "zero by construction and say nothing about future performance. File note: "
        + str(dep["note"])
        + "\n\n### 6.4 Face detection counts and one demo run\n\n"
        + md_table(["Session", "Frames seen", "No face", "Several faces", "Crops saved"], det_rows)
        + f"\n\nCamera check: {cam['face_found']}/{cam['frames']} frames with a face "
        f"({cam['note']}). Demo run ({run['date']}): {run['frames']} frames in "
        f"{run['elapsed_s']} s, mean {run['mean_fps']} fps, {run['with_face']} frames with a face, "
        f"{run['multi_face']} with several faces, {run['accepted']} accepted, window "
        f"{run['smoothing_window']}, threshold {run['threshold']}. Run note: {run['note']}"
        f"\n\nLabel: **[hand-copied from console output, not recomputable]**. Source: "
        f"`detection_counts.json` ({dc['counting_unit']})."
    )


def build_summary(results: Results) -> str:
    """Full Markdown text. Raises ValueError (listing the names) if a json is missing."""
    missing = [k for k in REQUIRED if k not in results]
    if missing:
        raise ValueError("missing result files: " + ", ".join(missing))
    parts = [
        "# Results summary\n\n"
        "Generated by `scripts/make_summary.py` from `reports/results/*.json`. Do not edit by "
        "hand: change the json or the generator and run it again.",
        _day2(results),
        _classifiers(results),
        _openset(results),
        _measures(results),
        _kmeans(results),
        _webcam(results),
    ]
    return "\n\n".join(parts) + "\n"
