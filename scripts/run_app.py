"""Start the local VisionID web app (v1.1). Local only: it listens on 127.0.0.1, never on the network.

    python scripts/run_app.py            # then open http://127.0.0.1:8000
    python scripts/run_app.py --port 8001

Faces are stored in data/people (git-ignored). The threshold comes from the ONE-person webcam
calibration (reports/results/webcam_deployment.json); it is NOT calibrated for several people.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from visionid.app import create_app  # noqa: E402
from visionid.haar import make_detector  # noqa: E402
from visionid.live import load_deployment  # noqa: E402
from visionid.orl import load_orl  # noqa: E402
from visionid.people import FEATURE_DIM  # noqa: E402
from visionid.verify import fit_pca  # noqa: E402

HOST = "127.0.0.1"
DEPLOYMENT = ROOT / "reports" / "results" / "webcam_deployment.json"
DATA_DIR = ROOT / "data" / "people"
STATIC_DIR = ROOT / "src" / "visionid" / "static"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    cfg = load_deployment(DEPLOYMENT)
    if cfg["candidate"] != "A":
        raise SystemExit("the app needs candidate A (PCA fitted on ORL only)")
    orl_train, _, _ = load_orl()
    pca = fit_pca("A", orl_train, np.empty((0, FEATURE_DIM), dtype=np.float32))
    app = create_app(pca, make_detector(), DATA_DIR, cfg, static_dir=STATIC_DIR)
    print(f"measure={cfg['measure']} n_components={cfg['n_components']} threshold={cfg['threshold']:.4f}")
    print(f"open http://{HOST}:{args.port}   (Ctrl+C to stop; local only)")
    uvicorn.run(app, host=HOST, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
