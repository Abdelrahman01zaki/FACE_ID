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

## Amendment 2 (2026-12-09, after `select`, before s3 is captured and before `test`)

- Outcome of `select` (measured): every one of the 16 AUROC grid values prints as 1.000, for both
  mahcosine and euclidean. Candidate A and n_components=10 were therefore chosen by the tie rule alone
  (smaller n, then A), not by evidence. mahcosine threshold 0.2916, euclidean threshold 2.9071,
  FRR = FAR = 0 on s2. s2 cannot tell the measures or n_components apart. Reported as a limitation.
- Possible cause (GUESS, untested): ORL impostors differ from webcam crops in camera, lighting and framing,
  so the separation may come from the domain and not from identity. It can only be probed with impostors
  from the same camera (see the volunteer clause below).
- Inference from reading `choose_threshold` (not yet verified on data): with perfect separation the
  threshold equals the largest genuine distance on s2, so it has no safety margin. Not changed.
  Expect a possible false-reject rate on s3.
- `test` is unchanged: s3 genuine crops, ORL `unknown_test` impostors, the frozen candidate, n_components
  and threshold. These frozen results are the reported result. Only FRR and the genuine distance
  distribution are informative there, since the impostors are the same ORL faces domain.
- Deployment calibration (declared before `test` runs): after the `test` result is committed, the live demo
  threshold may be recalibrated with `choose_threshold(rule="eer")` on s2 + s3 genuine distances against ORL
  `unknown_val` + `unknown_test` impostors, same candidate and n_components. It is a deployment parameter.
  No accuracy is claimed for it, and the report states that s3 was used for it. It is written by a committed
  script to reports/results/webcam_deployment.json.
- Volunteers (optional, only with explicit consent, local data only): sessions of other people (ids p02, p03)
  may be used only as additional impostors AFTER `test`, with the frozen threshold, never for selection.
  Only distances and rates are committed.
- s3 must be shot under lighting clearly different from s1 and s2 but still a normal use case (Haar must
  still detect the face). The lighting is described here by eye right after shooting, and that description
  is not used in any selection.

## Amendment 3 (2026-12-09, s3 captured, before `test` is run)

- s3 capture (measured, from the enroll output): 40/40 crops, frames_seen=206, zero_face=0,
  multi_face=11 (5.3%; s1 had 2 of 216, s2 had 0 of 196). Crop width min/median/max 246/310/371
  (Haar box 164/206/247), crop mean min/median/max 117/145/154.
- Integrity check by eye on the contact sheet (scripts/contact_sheet.py, output git-ignored), done before
  any distance was computed on s3: all 40 crops show the same single subject with the whole face inside
  the crop; no second face and no background-only crop. No crop is excluded. Rule: a crop may only be
  excluded for a capture failure seen by eye (not the subject, face cut off, no face), never because of
  a distance or an error rate. s3 is not re-shot.
- Deviation: the description of what changed in the lighting, required by Amendment 2, was not recorded
  at capture time. What is known: the crop mean range is wider than in s1 and s2, background brightness
  changes inside the session (reading of the contact sheet, by eye), and the head pose is mostly frontal.
  So s3 is NOT verified to be a clearly different lighting condition; it may be only a moderate change.
  Reported as a limitation, and a low FRR on s3 must not be read as robustness to lighting.
- Haar: multi_face rose to 5.3% on s3; the cause is unknown (GUESS: background or reflections).
  scripts/enroll.py keeps faces[0], not the largest box; all saved crops were checked by eye. The live demo
  must use the largest box and handle several faces explicitly (DESIGN).
- `test` is unchanged and is run once after this amendment is committed and pushed.

## Amendment 4 (2026-12-09, after `test` was committed at 4481c57, before any deployment distance is computed)

- Decision: the live-demo threshold follows the Amendment 2 deployment rule exactly:
  `choose_threshold(rule="eer")` on s2 + s3 genuine distances against ORL `unknown_val` + `unknown_test`
  impostors, mahcosine, candidate A, n_components=10 (the frozen selection). No safety margin is added.
- Reason (DESIGN): the s3 distances are already known (genuine max 0.318, ORL impostor min 0.877), so any
  margin chosen now would be tuned on data we have seen. Without impostors from the same camera there is no
  evidence for where a threshold should sit inside that gap.
- Expected value (INFERENCE from `choose_threshold`, to be checked by the script): with perfect separation the
  threshold equals the largest genuine distance over s2 + s3, about 0.318, i.e. zero margin.
- Consequence (limitation): on another day or in other light the demo may reject p01; that false-reject rate is
  not measured. The demo shows the live distance next to the threshold. No accuracy is claimed for this
  threshold, and the report states that s3 was used to set it.
- Euclidean is not calibrated for deployment; the demo uses mahcosine only.
- A properly calibrated threshold needs same-camera impostors (volunteer clause, P1), under a new amendment.

## Amendment 5 (2026-12-10, v1.1 local web app; no multi-person evaluation has been run)

- Scope: v1.1 adds a local web app (branch feature/local-app) that enrols and recognises several people on
  one computer. This amendment records what changed compared with the v1.0 demo and what is NOT known. It
  adds no accuracy result.
- Names (this replaces the v1.0 statement that no names are stored): the app stores, only on this computer
  under data/people/<id>/ (git-ignored), a display name, a consent record (consent text version
  2026-12-09-v1 and a UTC time) and the enrolled face data as 64x64 grayscale pixel vectors, which are
  biometric data. The id is random ("u" + 8 hex digits), never derived from the name. Delete removes the
  whole folder of one person. The v1.0 demo and scripts/enroll.py are unchanged.
- Consent (DESIGN): enrolment needs an explicit tick box, and the server refuses a person unless consent is
  literally true for this consent text version. Until the supervisor has answered the question about Law
  151/2020 (the README summary of the law comes from secondary sources and is not legal advice), only the
  author's own face or adults who agreed are enrolled.
- Gallery size (DESIGN): 40 crops per person, the size of the p01 gallery used to calibrate the threshold.
  The app refuses more than 40. INFERENCE: with fewer crops the nearest-neighbour distance can only grow,
  so the risk is more rejections, not more acceptances; with more crops it could shrink.
- Decision rule (DESIGN, not tuned on any data): per frame the largest Haar box is used, as in the demo.
  The distance to every enrolled person is computed with the same nn_scores (mahcosine, candidate A,
  n_components=10, PCA fitted on ORL known-train only and fixed). Each person's distance is smoothed on its
  own (median of the last 5 frames, cleared when no face is found). The person with the smallest smoothed
  distance is accepted if that distance is <= 0.3176, otherwise the result is Unknown. With one person
  this gives the same numbers as the demo (unit test on synthetic data). With several people it is
  untested on real faces.
- Threshold (unchanged from Amendment 4): 0.3176, one person, one webcam, impostors only from ORL. It is NOT
  calibrated for several people. No accuracy, FAR or FRR is claimed for several people. A real evaluation
  needs a new dated amendment with consenting adult volunteers, separate gallery, validation and test
  sessions, and impostors from the same camera.
- Differences from the demo that may move the distances (all UNMEASURED):
  - frames reach the server as JPEG from the browser (canvas.toBlob, quality 0.8, a GUESS) and are decoded
    with a colour decode followed by BGR2GRAY. The demo reads raw camera frames.
  - the browser asks for 640x480 as an ideal value. The demo opens the camera at its default resolution,
    which was not recorded. Haar minSize (80, 80) is in pixels, so the detection distance may differ.
  - enrolment saves a crop about every 300 ms (GUESS) and does not control pose or lighting. The p01
    gallery was one capture session.
  - crops are cut from the frame with margin 0.10. The p01 crops were saved with margin 0.25 and re-cut to
    0.10. INFERENCE: the same region unless a box touches the frame edge.
- Detector: same Haar cascade and parameters as the demo (a test compares the constants with
  scripts/webcam_demo.py), one shared cascade behind a lock. Enrolment accepts a frame only if exactly one
  face is found.
- Security design (DESIGN, 157 unit tests passed at commit 436c35e; not an audit and not a penetration
  test): server bound to 127.0.0.1; Host allowlist (localhost, 127.0.0.1); writes with a different Origin are
  refused; frames are raw image/jpeg bodies of at most 1,000,000 bytes whose JPEG header size (160 to 1920
  pixels per side) is checked before decoding; strict Content-Security-Policy and related headers on every
  response; the pages are a fixed whitelist and the script writes text with textContent only.
- Manual test (author's own face only, one machine): the Live page showed the enrolled name with distance
  0.037 (screenshot, not committed because it shows a face). Not recorded: browser and version, console
  messages, enrolment duration, request latency, whether the camera light turned off on leaving the page.
  The 0.037 comes from the same session and light as the enrolment, so it is not comparable with the s2/s3
  distances of Amendment 4 and is not an accuracy.
- Not done: any test with a second person, any presentation attack (photo or screen), other cameras or
  lighting, and any measurement of the effect of JPEG compression.
