"""Deployment threshold for the live demo (protocol Amendments 2 and 4). Run ONCE, after `test`.

    python scripts/webcam_deploy.py

Genuine: s2 + s3 crops. Impostors: ORL unknown_val + unknown_test. Frozen PRIMARY config from
webcam_selection.json (candidate, n_components, measure). EER rule, no margin. No accuracy is
claimed: the threshold is set on the data it is reported on, and s3 was used.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from visionid.verify import calibrate_deployment  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import webcam_eval as ev  # noqa: E402

DEPLOY = ev.RES_DIR / "webcam_deployment.json"


def main(pid="p01"):
    if DEPLOY.exists():
        raise SystemExit(f"deployment threshold already computed, refusing to run again: {DEPLOY}")
    if not ev.TEST_RESULT.exists():
        raise SystemExit("run and commit 'webcam_eval.py test' first (Amendment 2)")
    sel = json.loads(ev.SELECTION.read_text(encoding="utf-8"))
    if sel["pid"] != pid:
        raise SystemExit(f"selection was made for {sel['pid']}, not {pid}")
    cfg = sel["configs"][ev.PRIMARY]

    orl_train, imp_val, imp_test = ev.load_orl()
    gallery = ev.load_session(pid, "s1")
    if len(gallery) != sel["n_gallery"]:
        raise SystemExit("gallery size changed since selection")
    s2 = ev.load_session(pid, "s2")
    s3 = ev.load_session(pid, "s3")
    genuine = np.vstack([s2, s3])
    impostors = np.vstack([imp_val, imp_test])

    out = calibrate_deployment(cfg, orl_train, gallery, genuine, impostors)
    out.update({
        "pid": pid,
        "split_seed": ev.SPLIT_SEED,
        "crop_margin": ev.MARGIN,
        "genuine_sessions": ["s2", "s3"],
        "n_s2": int(len(s2)),
        "n_s3": int(len(s3)),
        "impostor_sets": ["ORL unknown_val", "ORL unknown_test"],
        "selection_threshold": float(cfg["threshold"]),
        "note": "deployment parameter only (Amendments 2 and 4); s3 used; no accuracy claimed",
    })
    DEPLOY.write_text(json.dumps(out, indent=2), encoding="utf-8")

    g, i = out["genuine_distance"], out["impostor_distance"]
    print(f"genuine s2+s3={out['n_genuine']}  ORL impostors={out['n_impostor']}  measure={out['measure']}"
          f"  candidate={out['candidate']}  n_components={out['n_components']}")
    print(f"selection threshold (s2 only) = {out['selection_threshold']:.4f}")
    print(f"deployment threshold (s2+s3)  = {out['threshold']:.4f}")
    print(f"genuine  distance min/median/max = {g['min']:.3f}/{g['median']:.3f}/{g['max']:.3f}")
    print(f"impostor distance min/median/max = {i['min']:.3f}/{i['median']:.3f}/{i['max']:.3f}")
    print(f"margin to nearest ORL impostor = {out['margin_to_nearest_impostor']:.4f}")
    print(f"on calibration data (not an accuracy): FRR={out['calib_FRR']:.3f}  FAR={out['calib_FAR']:.3f}")
    print(f"\nsaved {DEPLOY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
