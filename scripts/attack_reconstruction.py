"""scripts/attack_reconstruction.py — Security Lab v1.2 baseline hill-climbing attack.

Frozen procedure: reports/security_protocol.md (+ the 2026-12-11 frozen-procedure addition).
Talks to the app only via FastAPI's TestClient (/api/live), exactly as an external attacker
would see it. Never imports visionid.people during the attack loop itself (only during setup,
to enrol the throwaway victim, which the protocol's scope section permits).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from visionid.app import create_app
from visionid.data import load_faces
from visionid.features import PCA
from visionid.people import add_crops, create_person
from visionid.preprocessing import preprocess_images
from visionid.security_lab.artifacts import write_artifact_no_overwrite
from visionid.security_lab.schema import HistoricalBaselineResult

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "reports" / "results"
TMP_ROOT = ROOT / ".tmp_security_lab"

N_COMPONENTS = 10
MAX_QUERIES = 5000  # Frozen protocol budget; no environment override.
STOP_THRESHOLD = 0.3176     # frozen deployment threshold
SIGMA_FACTOR = 0.3          # GUESS: perturbation scale relative to each component's own std
CANDIDATE_SIDE = 200        # px; within frames.MIN_SIDE..MAX_SIDE
JPEG_QUALITY = 90
SEEDS = (0, 1, 2, 3, 4)


class WholeFrameDetector:
    """Mocked detector: always one box covering the whole frame. No real face, no cascade."""

    def __call__(self, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = gray.shape[:2]
        return [(0, 0, w, h)]


def prepare_temp_directory(tmp_root: Path) -> None:
    """Refuse to reuse or modify an existing throwaway experiment directory."""
    if tmp_root.exists():
        raise FileExistsError(f"refusing existing temporary directory: {tmp_root}")
    tmp_root.mkdir(parents=True, exist_ok=False)


def preflight_result_targets(paths: list[Path]) -> None:
    """Refuse existing result paths, including directories and dangling symlinks."""
    existing = [path for path in paths if path.exists() or path.is_symlink()]
    if existing:
        raise FileExistsError(f"refusing existing result path: {existing[0]}")


def publish_result_exclusive(path: Path, payload: dict) -> str:
    """Validate and atomically publish one compatible result without overwriting."""
    validated = HistoricalBaselineResult.model_validate(payload)
    data = json.dumps(
        validated.model_dump(mode="json"), indent=2, allow_nan=False
    ).encode("utf-8")
    return write_artifact_no_overwrite(path, data)


@dataclass
class QueryLog:
    index: int
    component: int
    sigma: float
    distance: float | None
    accepted: bool
    wall_time: float


def subjects(images: np.ndarray, y: np.ndarray, ids: range) -> np.ndarray:
    idx = np.where(np.isin(y, list(ids)))[0]
    return images[idx]


def build_server_client(victim_images: np.ndarray, tmp_root: Path) -> TestClient:
    """Server PCA (candidate A) on ORL subjects 11-39, disjoint from attacker (1-10) and
    victim (0). Enrols the victim BEFORE create_app() is called, because create_app()
    calls reload_galleries() exactly once, immediately, at construction time (MEASURED
    in app.py) -- so the gallery written to disk must already exist by then."""
    images, y = load_faces()
    server_train = subjects(images, y, range(11, 40))
    server_pca = PCA().fit(preprocess_images(server_train, equalize_hist=True))

    pid = create_person(tmp_root, "Security Lab Subject 0", consent=True)
    add_crops(tmp_root, pid, preprocess_images(victim_images, equalize_hist=True))

    deployment = {"measure": "mahcosine", "n_components": N_COMPONENTS, "threshold": STOP_THRESHOLD}
    app = create_app(server_pca, WholeFrameDetector(), tmp_root, deployment)
    return TestClient(app, base_url="http://localhost")


def build_attacker_pca(images: np.ndarray, y: np.ndarray) -> PCA:
    """Attacker's own PCA: ORL subjects 1-10, WITHOUT histogram equalization -- the attacker
    has their own face data but no knowledge of the server's internal preprocessing."""
    X = preprocess_images(subjects(images, y, range(1, 11)), equalize_hist=False)
    pca = PCA().fit(X)
    pca.set_n_components(N_COMPONENTS)
    return pca


def mean_of_other_subjects(images: np.ndarray, y: np.ndarray) -> np.ndarray:
    others = images[y != 0]
    return others.reshape(len(others), -1).astype(np.float32).mean(axis=0)


def z_to_jpeg(pca: PCA, z: np.ndarray) -> bytes:
    flat = pca.inverse_transform(z[None, :])[0]
    img = np.clip(flat, 0.0, 1.0).reshape(64, 64)
    img_u8 = (img * 255.0).round().astype(np.uint8)
    resized = cv2.resize(img_u8, (CANDIDATE_SIDE, CANDIDATE_SIDE), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    assert ok
    return buf.tobytes()


def query_server(client: TestClient, jpeg: bytes) -> float | None:
    r = client.post("/api/live", content=jpeg, headers={"content-type": "image/jpeg"})
    r.raise_for_status()
    return r.json()["distance"]


def hill_climb(
    client: TestClient, pca: PCA, z0: np.ndarray, sigma: np.ndarray, seed: int
) -> tuple[list[QueryLog], np.ndarray, float]:
    rng = np.random.default_rng(seed)
    z = z0.copy()
    best = query_server(client, z_to_jpeg(pca, z))
    logs: list[QueryLog] = []
    for i in range(MAX_QUERIES):
        if best is not None and best <= STOP_THRESHOLD:
            break
        c = int(rng.integers(0, N_COMPONENTS))
        step = float(rng.normal(0.0, sigma[c]))
        z_try = z.copy()
        z_try[c] += step
        t0 = time.perf_counter()
        d = query_server(client, z_to_jpeg(pca, z_try))
        elapsed = time.perf_counter() - t0
        accepted = d is not None and (best is None or d < best)
        logs.append(QueryLog(i, c, step, d, accepted, elapsed))
        if accepted:
            z, best = z_try, d
    if best is None:
        raise ValueError("hill-climb produced no valid distance; refusing an incomplete result")
    return logs, z, best


def random_baseline(
    client: TestClient, pca: PCA, z0: np.ndarray, sigma: np.ndarray, seed: int, n_queries: int
) -> tuple[list[QueryLog], np.ndarray, float]:
    rng = np.random.default_rng(seed + 10_000)
    best_z, best = z0.copy(), query_server(client, z_to_jpeg(pca, z0))
    logs: list[QueryLog] = []
    for i in range(n_queries):
        z_try = z0 + rng.normal(0.0, sigma)
        t0 = time.perf_counter()
        d = query_server(client, z_to_jpeg(pca, z_try))
        elapsed = time.perf_counter() - t0
        accepted = d is not None and (best is None or d < best)
        logs.append(QueryLog(i, -1, 0.0, d, accepted, elapsed))
        if accepted:
            best_z, best = z_try, d
    if best is None:
        raise ValueError("random baseline produced no valid distance; refusing an incomplete result")
    return logs, best_z, best


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Plain NumPy normalized cross-correlation. Descriptive only -- never 'face recovered'."""
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def run_baseline_defense() -> None:
    target_results = [RESULTS_DIR / f"attack_baseline_seed{seed}.json" for seed in SEEDS]
    preflight_result_targets(target_results)

    tmp_root = TMP_ROOT / "baseline"
    prepare_temp_directory(tmp_root)

    images, y = load_faces()
    victim_images = subjects(images, y, range(0, 1))
    attacker_pca = build_attacker_pca(images, y)
    sigma = SIGMA_FACTOR * np.sqrt(attacker_pca.explained_variance_)
    z0 = attacker_pca.transform(mean_of_other_subjects(images, y)[None, :])[0]
    target = preprocess_images(victim_images[:1], equalize_hist=False)[0].reshape(64, 64)

    client = build_server_client(victim_images, tmp_root)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        # Independence between runs: MultiVerifier's MedianSmoother never resets on its own
        # here (it only resets when no face is found, which never happens with
        # WholeFrameDetector). Without an explicit reset, each query would be contaminated
        # by leftover smoothing state from the previous seed or phase.
        client.app.state.engine.reset()
        climb_logs, climb_z, climb_d = hill_climb(client, attacker_pca, z0, sigma, seed)
        climb_img = np.clip(attacker_pca.inverse_transform(climb_z[None, :])[0], 0, 1).reshape(64, 64)
        client.app.state.engine.reset()
        base_logs, base_z, base_d = random_baseline(client, attacker_pca, z0, sigma, seed, len(climb_logs))
        base_img = np.clip(attacker_pca.inverse_transform(base_z[None, :])[0], 0, 1).reshape(64, 64)

        out = {
            "defense": "baseline",
            "seed": seed,
            "n_queries": len(climb_logs),
            "final_distance": climb_d,
            "crossed_threshold": climb_d <= STOP_THRESHOLD,
            "ncc_vs_subject0": ncc(climb_img, target),
            "baseline_random": {
                "n_queries": len(base_logs),
                "final_distance": base_d,
                "ncc_vs_subject0": ncc(base_img, target),
            },
            "queries": [asdict(q) for q in climb_logs],
            "baseline_queries": [asdict(q) for q in base_logs],
        }
        publish_result_exclusive(RESULTS_DIR / f"attack_baseline_seed{seed}.json", out)
        print(f"seed={seed} queries={len(climb_logs)} final_distance={climb_d}")


if __name__ == "__main__":
    run_baseline_defense()
