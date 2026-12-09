# Webcam demo protocol (frozen before s2 and s3 are captured)

Status of each decision is marked: MEASURED (a result we have), DESIGN (a choice made by reasoning,
not measured), GUESS (a number picked without evidence).

## 1. Scope

- One enrolled person, pseudonym `p01`. This is VERIFICATION ("is this p01?"), not identification.
- A real false-accept rate cannot be measured with one person. Impostors are ORL faces (different
  camera, lighting and framing), so the measured FAR is an OPTIMISTIC estimate. (DESIGN)
- Face data stays local: `data/` is git-ignored (checked with `git check-ignore`). Nothing is pushed.

## 2. Sessions (split by session, never by frame)

- s1 = gallery (40 crops, already captured). s2 = validation. s3 = test, used once.
- s2 and s3 are captured only after this file is committed, under lighting/time different from s1,
  with `scripts/enroll.py --id p01 --session s2|s3 --n 40 --every 5`. Ideally s3 on another day.
- Same-day sessions are weaker than FERET "duplicates" (images from a different date); we name
  them honestly in the report. (DESIGN)
- No distance, threshold or accuracy is computed on s2 or s3 before this commit.

## 3. Preprocessing

- Stored crops use margin 0.25 (measured on the saved meta.csv). They are re-cropped to margin 0.10
  from the Haar box and crop coordinates in meta.csv, then `preprocess_face_bgr` (64x64, INTER_AREA,
  histogram equalization).
- Margin 0.10 was chosen by looking at `framing_check.png` (closest to ORL framing without cutting
  the forehead). It was NOT measured. (DESIGN)

## 4. Distance measure

- Mahalanobis cosine: PCA features divided by sqrt(component variance), then cosine. (MEASURED on ORL)
- Evidence: scripts/day5_metrics.py, 10 seeds, rule fixed before the run (higher mean AUROC and
  higher AUROC in at least 8 of 10 seeds; the cut-off 8 is a GUESS). mahcosine AUROC 0.9510 vs
  euclidean 0.9064, higher in 10/10 seeds. No other measure passed the rule.
- Caveats: 5 measures were compared on ORL test data (multiple comparisons); the 10 seeds share the
  same 400 images; ORL is easier than a webcam. Euclidean is reported as a baseline, not as a choice.

## 5. PCA fit and gallery

- Candidate A: PCA fitted on the ORL known-train images of `open_set_split(seed=0)` (180 images).
- Candidate B: A plus the s1 crops (220 images).
- Candidate C (s1 only) is dropped: whitening on 40 images of one person mostly rescales
  within-person variation. (GUESS, not tested)
- The 10 ORL unknown people are never used in any PCA fit.
- Gallery = the 40 s1 crops. The score of a probe is its distance to the nearest s1 crop.

## 6. Selection on s2 (rules fixed now)

- Genuine probes: the 40 s2 crops. Impostor probes: ORL `unknown_val` images of the same split.
- For each candidate (A, B) and n_components in [10, 20, 30, 40, 60, 80, 100, 120]: compute AUROC of
  genuine vs impostor distances.
- Choose the highest AUROC. If two AUROCs differ by less than 0.005 (GUESS) take the smaller
  n_components, then A over B.
- Threshold: EER rule on s2 (same `choose_threshold` as the ORL protocol).
- Known risk (GUESS): ORL impostors are far from webcam faces, so the EER threshold may be too loose
  for a real person on the same camera. We state this in the report instead of hiding it.

## 7. Test on s3 (once)

- Genuine probes: the 40 s3 crops. Impostor probes: ORL `unknown_test` images.
- Report FRR, FAR (optimistic), AUROC and the chosen candidate, n_components and threshold.
- Detection is evaluated separately from recognition: Haar detection stats during capture come from
  the enroll summary (zero-face and multi-face frames). Haar was only checked in one sitting position.
- Euclidean is run through the same procedure as a baseline line in the table, not for selection.
- No result may be quoted that was not produced by the committed scripts.

## 8. Changes after this commit

- Any change is a dated amendment at the bottom with its reason. Results are then reported both ways.
  s3 is never re-shot or re-used for tuning.

## 9. Known limitations (to repeat in the README)

- 2D classical pipeline: a printed photo can fool it; no liveness check (not Apple Face ID).
- One person, same camera and room family; FAR with real impostors is not measured.
- Only 5 ORL unknown people per split, so FAR is unstable across splits.
- mypy checks `src/` only; scripts are linted by ruff but not type-checked.

## 10. Deferred (only if measured and time allows)

- Distance-from-face-space filter for Haar false positives; OSNN distance ratio.
- Two volunteers, with consent and local data only, added later as new sessions under an amendment.

## Amendment 1 (2026-12-09, before any distance, threshold or accuracy was computed on s2 or s3)

- Clarification of section 6: "within 0.005" is read as follows. Every choice whose AUROC is less than
  0.005 below the best AUROC (strict) is tied. Among the tied choices take the smaller n_components,
  then A before B. Implemented in `pick_config` (src/visionid/verify.py) and covered by tests.
- The euclidean baseline goes through the same selection on s2 and gets its own candidate,
  n_components and threshold. It is reported as a baseline, not used to choose the measure.
- Code: src/visionid/verify.py and scripts/webcam_eval.py. `select` writes
  reports/results/webcam_selection.json and refuses to run twice. `test` writes
  reports/results/webcam_test.json and refuses to run twice.
- Order of work: commit and push this file with the code, run `select` once, commit and push its json,
  then shoot s3 (clearly different lighting, ideally another day), then run `test` once.
- Observation on s2 made by eye on a contact sheet before `select`: the lighting change relative to s1
  is mild (more even light, narrower pose range). No protocol change. It is reported as a limitation:
  a threshold calibrated on a mild session may be too tight for s3.
