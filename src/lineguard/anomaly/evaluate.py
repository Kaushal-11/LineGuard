"""Collect per-category results into summary.csv (with a mean row).

    python -m lineguard.anomaly.evaluate --name b0_patchcore
"""

from __future__ import annotations

import argparse
import json

from lineguard.paths import results_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    import pandas as pd

    run_dir = results_dir() / "anomaly" / args.name
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run_dir.glob("*.json"))]
    if not rows:
        raise FileNotFoundError(f"No category results in {run_dir}")
    df = pd.DataFrame(rows).set_index("category").sort_index()
    df.loc["mean"] = df.mean(numeric_only=True)
    df.to_csv(run_dir / "summary.csv", float_format="%.4f")
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
