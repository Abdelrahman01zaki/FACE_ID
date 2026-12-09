"""Write reports/results_summary.md from the committed json files in reports/results/."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from visionid.summary import REQUIRED, build_summary  # noqa: E402

RES_DIR = Path("reports/results")
OUT = Path("reports/results_summary.md")


def main() -> None:
    results = {}
    for stem in REQUIRED:
        path = RES_DIR / f"{stem}.json"
        if not path.exists():
            sys.exit(f"missing file: {path}")
        with open(path, encoding="utf-8") as f:
            results[stem] = json.load(f)
    text = build_summary(results)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
