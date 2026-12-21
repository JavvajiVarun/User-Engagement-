"""Run the full pipeline (about 3 minutes). Put the raw comment files in data/raw first (see README)."""
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

STEPS = [
    "build_dataset",       # 1. one combined dataset (comments + visits, views, votes, posts, joins, lurkers) + checks
    "engagement_metrics",  # 2. DAU/WAU/MAU, stickiness, DAU by definition, cohort retention
    "user_tiers",          # 3. lurker -> voter -> commenter -> creator, month-to-month movement
    "train_model",         # 4. user features, segments, drop-off model
    "reply_effect",        # 5. product question: does a reply bring new users back?
    "export_dashboard_data",  # 6. small data files for the dashboard
    "build_dashboard",     #    dashboard/index.html (opens in any browser)
]
METRICS = ["data_quality", "metrics_engagement", "metrics_tiers", "metrics_model", "metrics_reply_effect"]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n=== {step} ===")
        runpy.run_path(str(ROOT / "src" / f"{step}.py"), run_name="__main__")
    merged = {name: json.loads((ROOT / "reports" / f"{name}.json").read_text()) for name in METRICS}
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(merged, indent=2))
    print("\nDone. See reports/metrics.json, reports/figures/ and reports/dashboard_data/")
