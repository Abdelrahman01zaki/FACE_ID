# Security Lab protocol: score-based face reconstruction (v1.2)

Frozen before any attack script is run, following the same discipline as
reports/webcam_protocol.md: fixed rules, dated amendments for anything that changes afterward,
every result labelled measured, guess or post-hoc.

## Goal

Measure how much an attacker can learn about an enrolled face using ONLY the `distance` value
returned by `POST /api/live`, with no other access to the server, the gallery, or any source
code. This is a hill-climbing / score-based reconstruction attack in the style of Adler (2004)
and Galbally et al. (2009) against Eigenface-based verification systems.

## Scope and ethics

- The "victim" is ORL subject 0 (ten faces). No real face of the author or any other person is
  used in this protocol.
- The victim's ten ORL images are enrolled as the gallery of one throwaway person in a temporary
  data directory, never the author's own enrolment.
- The attack calls POST /api/live exactly as an external attacker would, reading only the JSON
  response. It does not import visionid.people, does not read the data directory, and does not
  read the gallery images directly. Deviation (recorded here, not mid-run): it talks to the app
  through FastAPI's TestClient (in-process ASGI) rather than a separate uvicorn process and
  sockets, because the HTTP contract (request in, JSON out) is identical either way and this
  avoids managing a background server process. No attack logic depends on this choice.
- No real face of a third party is used at any point in this protocol.

## Frozen attack procedure (before any run)

1. Candidate image: a (64, 64) float32 array in [0, 1].
2. Start: the per-pixel mean of all 360 ORL images that do NOT belong to subject 0 (an "average
   stranger" face).
3. Attacker's own PCA basis: fitted only on ORL subjects 1-10 (100 images), never subject 0 and
   never the server's own training images beyond what subjects 1-10 provide. This models an
   attacker who has their own small face dataset, not access to the server's training data.
4. Step: pick one of the first N_COMPONENTS (10) components of the attacker's PCA, add a random
   perturbation drawn from N(0, sigma) along that component, clip to [0, 1], upscale to 200x200,
   encode as JPEG quality 90, call /api/live with a mocked detector box covering the whole frame.
5. Accept the step if the returned distance is strictly smaller than the current best; otherwise
   discard it and try a different random component/perturbation.
6. Stop after MAX_QUERIES = 5000 (a guess) or when distance <= 0.3176, whichever comes first.
7. Record every query: index, component, sigma, returned distance, accepted (yes/no), wall-clock
   time. Save the final candidate image.
8. Repeat for 5 independent seeds.

## Frozen procedure addition (added before any query is run, dated 2026-12-11)

- Server's candidate-A PCA is fitted on ORL subjects 11-39 (290 images) only, via
  preprocess_images(..., equalize_hist=True), disjoint from both the attacker's basis
  (subjects 1-10) and the victim (subject 0). This prevents victim or attacker data from
  leaking into the server's own training basis, following the same disjointness
  discipline as data.assert_disjoint().
- The attacker's own PCA is fitted on ORL subjects 1-10 WITHOUT histogram equalization
  (preprocess_images(..., equalize_hist=False)), modeling an attacker who has their own
  face dataset but no knowledge of the server's internal preprocessing pipeline -- the
  attacker never assumes the server equalizes images. This follows Adler (2003/2004),
  whose attacker eigenfaces were built from a separate "break-in set", not the target's
  own processing pipeline.
- Known deviation: /api/live returns `result.best_smoothed` (median of the last 5 frames,
  visionid.live.MedianSmoother), not a raw single-shot distance. The hill-climbing attack
  therefore climbs a smoothed, noisier score than the simplest textbook formulation; this
  may inflate the query count needed and is expected to make the attack weaker, not
  stronger, than an attack against a raw per-frame score. MAX_QUERIES=5000 is evaluated
  against this smoothed signal, not a theoretical raw-score budget.
- The script calls the server's MultiVerifier.reset() before every independent run
  (each hill-climb and each random-baseline call), so no run inherits smoothing state
  from a previous seed or phase. Without this, the "5 independent seeds" requirement
  above would not hold (caught in review, before any query was run).

## Metrics (frozen before the first run)

- Primary: final distance, and queries needed to cross 0.3176 (or "did not cross").
- Secondary, descriptive only, never claimed as "the face was recovered": normalized
  cross-correlation (plain NumPy, no new dependency) between the final candidate and the nearest
  real ORL image of subject 0, computed AFTER the run, with no influence on the attack itself.
- Baseline: same query budget spent on pure random search (keep the best of N random images,
  no hill-climbing) to show what hill-climbing adds over blind guessing.

## Defences to test, in order, each its own dated amendment

1. Baseline (no defence) -> Amendment 1.
2. Quantized distance: round to the nearest 0.05 before it leaves the API. Re-run identically.
3. Rate limiting: cap requests per source per minute (the cap is chosen from the baseline timing
   data, not guessed in advance). Re-run and report wall-clock time, not just query count.
4. (Optional, cut first if short on time) Binary response only (accepted/not accepted, no
   distance at all), re-run for comparison.

## What this protocol does NOT claim

- Does not claim the app is "secure" or "insecure" in general; it measures one attack surface
  (the distance field of one endpoint) under one algorithm.
- Does not test presentation attacks (a separate, later protocol).
- The gallery here is 10 ORL images (ORL's own limit per subject), smaller than v1.1's 40-crop
  enrolment; no claim is made that these numbers transfer to the 40-crop deployment.

## Amendment log

(Amendments are appended below this line as the attack is actually run.)

## Amendment 1 (baseline, no defence) -- dated 2026-12-11, measured

Full run: MAX_QUERIES=5000 (the frozen cap), 5 independent seeds (0-4). Each hill-climb was
immediately followed by a random-baseline run spending the same query budget. Wall clock for
all 10 runs combined: 44.059s (measured, `time python scripts/attack_reconstruction.py`).

- Hill-climb crossed the 0.3176 threshold in 5/5 seeds, after 356-685 queries
  (mean 525.4), reaching final distances of 0.2995-0.3161
  (mean 0.3087), all strictly below the threshold.
- Random baseline, given the SAME query budget as its matched hill-climb run, crossed the
  threshold in 0/5 seeds: final distances stayed at 1.1617-1.2128
  (mean 1.1858) -- roughly 3.8x
  further from the threshold than the matched hill-climb result, at the same query cost. This
  is the measured evidence the protocol's baseline comparison was designed to produce: hill-
  climbing adds real value over blind random search at this query budget.
- Secondary, descriptive-only metric (never "face recovered"): normalized cross-correlation
  against the nearest real ORL image of subject 0 was 0.2137-0.6371
  for the hill-climb candidates (mean 0.4757) versus
  0.5098-0.6453 for the random-baseline candidates
  (mean 0.5920). These ranges overlap substantially, so unlike the distance
  metric, NCC alone does not clearly separate the two conditions at this query budget -- no
  claim is made from NCC about visual similarity to the victim.
- Representative figure: reports/figures/14_reconstruction_baseline.png -- the hill-climb
  candidate from seed 4 (final distance 0.3109), chosen as the seed
  whose final distance is closest to the 5-seed median (0.3109). This selection is a
  post-hoc reporting choice made now, not part of the frozen attack procedure, and the image was
  regenerated by deterministically re-running seed 4's hill-climb (same RNG seed, same
  disjoint PCA splits) since the committed script does not itself save candidate images.


## Amendment 2 (Defence #2: quantized distance) -- frozen procedure, dated 2026-12-11, written BEFORE the run

Results of this amendment are appended in a separate section after the run.

**A. Intervention.** The attack script's own deployment dict gets `"quantize_step": 0.05`
(no shared or production config is touched). Quantization is applied only in the HTTP response
layer: the `distance` field is rounded to the nearest multiple of 0.05, ties half-up. The
recognition decision (`MultiVerifier.step()`, `best_smoothed <= threshold`) and the exposed
`threshold` field are unchanged. The step 0.05 was frozen before any run and is NOT optimised;
the threshold 0.3176 lies inside the bin [0.275, 0.325), whose exposed value is 0.30.

**B. Controls.** Same seeds (0-4), victim, server and attacker PCA splits, mutation strategy,
sigma, MAX_QUERIES = 5000 and random-baseline design as Amendment 1. A hill-climb step is still
accepted iff the returned (now exposed) distance is strictly smaller than the current best.

**C. Clarification of step 6 and of "crossed" (added before the run).** Step 6 says "stop when
distance <= 0.3176". That wording was written when the exposed distance equalled the raw one.
Under quantization they differ (an exposed 0.30 can correspond to any raw distance in [0.275, 0.325),
and the part above 0.3176 is rejected by the server). The operational rule is therefore: the attacker stops, and the run
counts as a success, when the response has `state == "match"`, i.e. the server's own accept
decision. For the baseline this is equivalent (match iff accepted); this is checked by re-running
the baseline with the updated script and comparing, seed by seed, against the backed-up
Amendment 1 JSON files: number of queries, success, final distance, and the per-query
sequence of returned distances and accepted flags. Any difference must be explained before
the quantized run is started.

**D. Evaluator-only ground truth.** The harness records the raw `best_smoothed` and `accepted` of
every query by wrapping `engine.step`. The wrapper only observes: it returns the original
result object unchanged, does not alter call order, arguments or engine state. These values
are never used by the attack logic and never appear in any API response. Each run is reported with three separate quantities: attacker
success (`match`), the exposed distance the attacker saw, and the raw distance.

**E. Reporting rules.** Per seed and aggregated: success yes/no, queries to success (mean and
median), runs that hit MAX_QUERIES reported separately as censored (never averaged in as if
completed), final raw vs final exposed distance, budget-exhaustion count, NCC computed as in
Amendment 1 with the same descriptive-only caveat. Every number is computed by a script from the
JSON result files.

**F. What this experiment does and does not show.** Quantization reduces the precision of the
distance information exposed by the API. It does not guarantee resistance to score-based
reconstruction attacks. Adaptive attacks may be able to exploit quantized biometric scores; this
possibility is not tested or established by this experiment, and no literature claim is made here
(literature verification is pending and will be documented separately). The recognition decision
remains based on the original, unquantized
distance, and the accept/reject state may itself leak information about the score near the
threshold. The attack here is a simple random-perturbation hill-climb, not Adler's full adaptive
algorithm, so a failed run would not prove resistance and a successful one would not be a general
verdict. Other step sizes would need a separate, newly dated amendment frozen before its run.


## Amendment 2a (clarifications to Amendment 2), dated 2026-12-11, written BEFORE any run of the updated script

**A. Scope of "match iff accepted".** Amendment 2, section C, treats the server's
`state == "match"` as equivalent to the baseline accept rule. In the application code
`state == "match"` requires `accepted` AND a resolvable person name, so `accepted` is
necessary but not by itself sufficient. The victim is enrolled before the application starts,
so equivalence is expected here, but it is checked, not assumed: for every POST, including the
initial one, the harness asserts that `state == "match"` if and only if the evaluator's raw
`accepted` flag is true, and aborts the run on any disagreement.

**B. Counting and the matched random baseline.** POSTs are numbered from 1 and the initial
POST is number 1. The random baseline keeps the Amendment 1 design: one initial POST plus as
many further POSTs as the corresponding hill-climb made in its loop, so both make the same
total number of POSTs. It has no stop rule and is a budget-matched control, not an attacker.
It succeeds if at least one of its POSTs has raw `accepted` true (evaluator-only ground
truth, never used by attack logic); `first_match_index` is the 1-based number of the first
such POST, or null. If the hill-climb's initial POST already matches, it makes no loop
queries, is recorded as initial_match, and the baseline makes only its initial POST.
`n_queries` keeps its Amendment 1 meaning: the number of loop queries, excluding the initial
POST. Total POSTs per run are `n_queries + 1`; `first_match_index` counts POSTs, not loop
queries.

**C. Result files and the no-quantization comparison.** The updated script never writes to the Amendment 1 file names,
never overwrites an existing result file, and refuses to start if a target file
exists. The no-quantization re-run is compared with the backed-up Amendment 1 JSON
by exact equality on the following fields, using the actual JSON paths: top-level
`defense`, `seed`, `n_queries`, `final_distance`, `crossed_threshold`,
`ncc_vs_subject0`; `baseline_random.n_queries`, `baseline_random.final_distance`,
`baseline_random.ncc_vs_subject0`; and, for every entry of `queries` and of
`baseline_queries` (compared position by position), `index`, `component`, `sigma`,
`distance` and `accepted`. In these per-query entries `accepted` keeps its Amendment 1
meaning (the probe improved on the best distance so far) and is not the server's accept
flag; the server's raw decision is recorded separately as `raw_accepted`. The comparison
excludes the per-query run-specific field `wall_time` and the output file names. Fields
introduced after Amendment 1, including `raw_accepted` and run-level acceptance
summaries, are outside the comparison as stated above. Any difference is reported and
explained before the quantized run.
