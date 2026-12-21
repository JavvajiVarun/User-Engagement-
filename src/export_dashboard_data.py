"""Export small, dashboard-ready JSON files ({rows, meta}) from the pipeline outputs."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / "reports", ROOT / "dashboard" / "data"
CODE = Path(__file__).read_text()
OUT.mkdir(parents=True, exist_ok=True)


def save(name, rows, inputs):
    meta = [{"label": "export_dashboard_data.py", "value": CODE, "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}))


m = json.loads((R / "metrics.json").read_text())
daily = pd.read_csv(R / "dashboard_data" / "daily_engagement.csv")
save("daily", [{"date": r.date[:10], "dau_visit": int(r.dau_visit), "dau_vote": int(r.dau_vote),
                "dau_comment": int(r.dau_comment), "dau_post": int(r.dau_post),
                "wau": None if pd.isna(r.wau) else int(r.wau), "mau": None if pd.isna(r.mau) else int(r.mau)}
               for r in daily.itertuples()], "reports/dashboard_data/daily_engagement.csv")

coh = pd.read_csv(R / "dashboard_data" / "cohort_retention.csv", index_col=0)
sizes = m["metrics_engagement"]["cohort_sizes"]
start = pd.Timestamp("2008-03-01")
rows = []
for cw, row in coh.iterrows():
    for k, v in row.items():
        if not pd.isna(v):
            rows.append({"cohort": (start + pd.Timedelta(weeks=int(cw))).strftime("%Y-%m-%d"),
                         "cohort_size": int(sizes[str(int(cw))]), "week": int(k), "retention_pct": round(float(v) * 100, 1)})
save("cohorts", rows, "reports/dashboard_data/cohort_retention.csv")

t = m["metrics_tiers"]
save("tier_mix", [{"month": mo, "tier": tier, "share_pct": round(v * 100, 1)}
                  for mo, d in t["tier_mix_by_month"].items() for tier, v in d.items()], "reports/metrics_tiers.json")
save("tier_moves", [{"from": a, "to": b, "share_pct": round(v * 100, 1)}
                    for a, d in t["tier_transition_avg_apr_may_jun"].items() for b, v in d.items()], "reports/metrics_tiers.json")

mo = m["metrics_model"]
save("segments", [{"segment": s["segment"], "users": int(s["users"]), "share_of_users_pct": round(s["share_of_users"] * 100, 1),
                   "median_visit_days_28d": s["median_visit_days_28d"], "avg_comments_28d": round(s["avg_comments_28d"], 1),
                   "drop_off_pct": round(s["drop_off_rate"] * 100, 1)} for s in mo["segments"]], "reports/metrics_model.json")
save("feature_sets", [{"features": k, "roc_auc": round(v["roc_auc"], 3), "pr_auc": round(v["pr_auc"], 3)}
                      for k, v in mo["feature_set_comparison"].items()], "reports/metrics_model.json")
save("tier_auc", [{"tier": k, "users": v["users"], "drop_off_pct": round(v["drop_rate"] * 100, 1),
                   "auc_comments_only": round(v["auc_comments_only"], 2), "auc_all_features": round(v["auc_all_signals"], 2)}
                  for k, v in mo["by_tier"].items()], "reports/metrics_model.json")

sc = pd.read_csv(R / "dashboard_data" / "user_scores_test.csv")
dec = sc.groupby("risk_decile").agg(users=("dropped_off", "size"), drop=("dropped_off", "mean")).reset_index()
save("deciles", [{"risk_decile": int(r.risk_decile), "users": int(r.users), "drop_off_pct": round(r.drop * 100, 1)}
                 for r in dec.itertuples()], "reports/dashboard_data/user_scores_test.csv")
top = sc.sort_values("dropoff_probability", ascending=False).head(200)
save("at_risk", [{"user_id": r.user_id, "tier": r.tier, "segment": r.segment, "visit_days_28d": int(r.visit_days_28d),
                  "days_since_last_visit": int(r.days_since_last_visit), "comments_28d": int(r.comments_28d),
                  "dropoff_pct": round(r.dropoff_probability * 100, 1)} for r in top.itertuples()],
     "reports/dashboard_data/user_scores_test.csv (top 200 by drop-off probability)")

re_ = m["metrics_reply_effect"]
save("reply_effect", [
    {"method": "Naive comparison", "effect_pp": round(re_["naive_difference_pp"], 1), "ci_low_pp": None, "ci_high_pp": None},
    {"method": "Regression with controls", "effect_pp": round(re_["regression_adjusted_effect_pp"], 1),
     "ci_low_pp": round(re_["regression_ci95_pp"][0], 1), "ci_high_pp": round(re_["regression_ci95_pp"][1], 1)},
    {"method": "Propensity matching", "effect_pp": round(re_["matched_effect_pp"], 1),
     "ci_low_pp": round(re_["matched_ci95_pp"][0], 1), "ci_high_pp": round(re_["matched_ci95_pp"][1], 1)}],
    "reports/metrics_reply_effect.json")
print("ok")
