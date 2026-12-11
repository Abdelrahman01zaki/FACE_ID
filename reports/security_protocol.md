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
