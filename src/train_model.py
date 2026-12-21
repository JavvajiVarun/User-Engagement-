"""User features, K-Means segments and the drop-off model for ALL users (lurkers included).

Every user who visited recently, described by visits, sessions, views, votes, comments,
posts and joins from the combined dataset (data/combined/user_day_events.parquet).
  * Label: dropped off = no visit at all in the next 28 days.
  * Out-of-time: train at day 56 (Apr 26), test at day 84 (May 24), 56-day lookback.
  * Compares feature sets to answer: "how much do private signals add over comments alone?"
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from plot_style import AQUA, BLUE, GRAY, ORANGE, TEXT2, plt

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data" / "combined" / "user_day_events.parquet"
REPORTS, FIGS = ROOT / "reports", ROOT / "reports" / "figures"
TRAIN_SNAPSHOT, TEST_SNAPSHOT = 56, 84
SEED = 42

COMMENT_FEATURES = ["comments_28d", "comment_days_28d", "comments_56d", "days_since_last_comment",
                    "votes_received_28d", "posts_28d"]
VISIT_FEATURES = ["visit_days_7d", "visit_days_28d", "visit_days_56d", "days_since_last_visit",
                  "visit_trend_14d", "sessions_28d", "sessions_per_visit_day"]
CONSUMPTION_FEATURES = ["post_views_28d", "views_per_session", "votes_given_28d", "vote_days_28d",
                        "votes_per_view", "subreddit_joins_56d"]
ALL_FEATURES = VISIT_FEATURES + CONSUMPTION_FEATURES + COMMENT_FEATURES


def snapshot(ev: pd.DataFrame, s: int) -> pd.DataFrame:
    h = ev[(ev["day"] >= s - 56) & (ev["day"] < s)].assign(
        vote_day=lambda d: (d["votes_given"] > 0).astype(int), comment_day=lambda d: (d["comments"] > 0).astype(int))
    l28 = h[h["day"] >= s - 28]
    g56, g28 = h.groupby("user_id"), l28.groupby("user_id")
    f = pd.DataFrame({
        "visit_days_56d": g56["day"].nunique(),
        "days_since_last_visit": s - 1 - g56["day"].max(),
        "comments_56d": g56["comments"].sum(),
        "subreddit_joins_56d": g56["subreddit_joins"].sum(),
    })
    f = f.join(pd.DataFrame({
        "visit_days_28d": g28["day"].nunique(),
        "sessions_28d": g28["sessions"].sum(),
        "post_views_28d": g28["post_views"].sum(),
        "votes_given_28d": g28["votes_given"].sum(),
        "vote_days_28d": g28["vote_day"].sum(),
        "comments_28d": g28["comments"].sum(),
        "comment_days_28d": g28["comment_day"].sum(),
        "posts_28d": g28["posts"].sum(),
        "votes_received_28d": g28["votes_received"].sum(),
    }), how="inner")  # population: visited at least once in the last 28 days
    f["visit_days_7d"] = h[h["day"] >= s - 7].groupby("user_id")["day"].nunique().reindex(f.index).fillna(0)
    last14 = h[h["day"] >= s - 14].groupby("user_id")["day"].nunique().reindex(f.index).fillna(0)
    prev14 = h[(h["day"] >= s - 28) & (h["day"] < s - 14)].groupby("user_id")["day"].nunique().reindex(f.index)
    f["visit_trend_14d"] = last14 / prev14
    f["sessions_per_visit_day"] = f["sessions_28d"] / f["visit_days_28d"]
    f["views_per_session"] = f["post_views_28d"] / f["sessions_28d"]
    f["votes_per_view"] = f["votes_given_28d"] / f["post_views_28d"].replace(0, np.nan)
    last_c = h[h["comments"] > 0].groupby("user_id")["day"].max()
    f["days_since_last_comment"] = (s - 1 - last_c).reindex(f.index)  # NaN = no comment in 56 days
    fut = ev[(ev["day"] >= s) & (ev["day"] < s + 28)]["user_id"].unique()
    f["dropped_off"] = (~f.index.isin(fut)).astype(int)
    f["tier"] = np.select([f["posts_28d"] > 0, f["comments_28d"] > 0, f["votes_given_28d"] > 0],
                          ["Creator", "Commenter", "Voter"], "Lurker")
    return f


SEG_FEATURES = ["visit_days_28d", "days_since_last_visit", "views_per_session", "votes_per_view",
                "comments_28d", "posts_28d"]
LOG_SEG = ["visit_days_28d", "views_per_session", "comments_28d", "posts_28d"]
DASH = REPORTS / "dashboard_data"


def _seg_matrix(d):
    X = d[SEG_FEATURES].fillna(0).copy()
    for c in LOG_SEG:
        X[c] = np.log1p(X[c])
    return X.values


def segments(tr, te):
    """K-Means (k=4) fit on the train snapshot, applied to the test snapshot; names from profiles."""
    scaler = StandardScaler().fit(_seg_matrix(tr))
    km = KMeans(4, n_init=10, random_state=SEED).fit(scaler.transform(_seg_matrix(tr)))
    lab = km.predict(scaler.transform(_seg_matrix(te)))
    prof = te.assign(seg=lab).groupby("seg")[SEG_FEATURES].median()
    prof["mean_comments"] = te.assign(seg=lab).groupby("seg")["comments_28d"].mean()
    names = {prof["mean_comments"].idxmax(): "Contributors"}
    rest = [i for i in prof.index if i not in names]
    fading = prof.loc[rest, "days_since_last_visit"].idxmax()
    names[fading] = "Fading users"
    rest.remove(fading)
    voters = prof.loc[rest, "votes_per_view"].idxmax()
    names[voters] = "Engaged regulars"
    rest.remove(voters)
    for r in rest:
        names[r] = "Casual readers"
    return pd.Series(lab, index=te.index).map(names)


def lgbm():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2,
                              random_state=SEED, verbose=-1)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(EVENTS)
    tr, te = snapshot(ev, TRAIN_SNAPSHOT), snapshot(ev, TEST_SNAPSHOT)
    yt = te["dropped_off"]

    sets = {"Comments only": COMMENT_FEATURES, "Visits only": VISIT_FEATURES,
            "Visits + views + votes": VISIT_FEATURES + CONSUMPTION_FEATURES, "All signals": ALL_FEATURES}
    compare, preds = {}, {}
    for name, cols in sets.items():
        m = lgbm().fit(tr[cols], tr["dropped_off"])
        p = m.predict_proba(te[cols])[:, 1]
        preds[name] = p
        compare[name] = {"roc_auc": round(roc_auc_score(yt, p), 4), "pr_auc": round(average_precision_score(yt, p), 4)}
    lr = make_pipeline(SimpleImputer(strategy="constant", fill_value=60),
                       FunctionTransformer(lambda X: np.log1p(np.clip(X, 0, None))), StandardScaler(),
                       LogisticRegression(max_iter=3000)).fit(tr[ALL_FEATURES], tr["dropped_off"])
    p_lr = lr.predict_proba(te[ALL_FEATURES])[:, 1]
    compare["All signals (logistic regression)"] = {"roc_auc": round(roc_auc_score(yt, p_lr), 4),
                                                    "pr_auc": round(average_precision_score(yt, p_lr), 4)}

    full = lgbm().fit(tr[ALL_FEATURES], tr["dropped_off"])
    p = full.predict_proba(te[ALL_FEATURES])[:, 1]
    by_tier = {}
    for t in ["Creator", "Commenter", "Voter", "Lurker"]:
        m = (te["tier"] == t).values
        by_tier[t] = {"users": int(m.sum()), "drop_rate": round(float(yt[m].mean()), 4),
                      "auc_all_signals": round(roc_auc_score(yt[m], p[m]), 4) if yt[m].nunique() == 2 else None,
                      "auc_comments_only": round(roc_auc_score(yt[m], preds["Comments only"][m]), 4) if yt[m].nunique() == 2 else None}
    seg = segments(tr, te)
    seg_tab = te.assign(segment=seg).groupby("segment").agg(
        users=("dropped_off", "size"), median_visit_days_28d=("visit_days_28d", "median"),
        median_days_since_last_visit=("days_since_last_visit", "median"),
        median_views_per_session=("views_per_session", "median"), median_votes_per_view=("votes_per_view", "median"),
        avg_comments_28d=("comments_28d", "mean"), drop_off_rate=("dropped_off", "mean"))
    seg_tab["share_of_users"] = seg_tab["users"] / seg_tab["users"].sum()
    seg_tab = seg_tab.sort_values("median_visit_days_28d", ascending=False)
    order = np.argsort(-p)
    k = len(p) // 10
    contrib = full.booster_.predict(te[ALL_FEATURES], pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(0), index=ALL_FEATURES).sort_values(ascending=False)

    results = {
        "note": "All users who visited in the 28 days before the snapshot.",
        "label": "dropped_off = no visit in the next 28 days",
        "train_users": int(len(tr)), "test_users": int(len(te)),
        "train_drop_rate": round(float(tr["dropped_off"].mean()), 4),
        "test_drop_rate": round(float(yt.mean()), 4),
        "feature_set_comparison": compare,
        "by_tier": by_tier,
        "segments": seg_tab.round(4).reset_index().to_dict(orient="records"),
        "top_decile_drop_rate": round(float(yt.values[order[:k]].mean()), 4),
        "bottom_decile_drop_rate": round(float(yt.values[order[-k:]].mean()), 4),
        "top_drivers": [{"feature": f, "mean_abs_shap": round(float(imp[f]), 4)} for f in imp.index[:8]],
    }
    DASH.mkdir(parents=True, exist_ok=True)
    scores = te[["tier", "visit_days_28d", "days_since_last_visit", "comments_28d", "votes_given_28d", "dropped_off"]].copy()
    scores.insert(0, "user_id", te.index)
    scores["segment"] = seg.values
    scores["dropoff_probability"] = p
    scores["risk_decile"] = pd.qcut(pd.Series(p).rank(method="first", ascending=False), 10, labels=range(1, 11)).values
    scores.to_csv(DASH / "user_scores_test.csv", index=False)

    rate = float(yt.mean())
    dec = pd.qcut(pd.Series(p).rank(method="first", ascending=False), 10, labels=range(1, 11))
    lift = pd.Series(yt.values).groupby(dec, observed=True).mean()
    fig, axes2 = plt.subplots(1, 2, figsize=(13, 3.8))
    fig.subplots_adjust(wspace=0.6)
    axes2[0].bar(lift.index.astype(int), lift.values, color=BLUE, width=0.7)
    axes2[0].axhline(rate, color=GRAY, lw=1, ls="--")
    axes2[0].text(10.4, rate + 0.02, f"average {rate:.0%}", ha="right", color=TEXT2, fontsize=9)
    axes2[0].set(title="Actual drop-off by predicted-risk decile", xlabel="Risk decile (1 = highest risk)",
                 ylabel="Actual drop-off rate", xticks=range(1, 11), ylim=(0, 1))
    axes2[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes2[0].grid(axis="x", visible=False)
    st = seg_tab[::-1]
    axes2[1].barh(st.index, st["drop_off_rate"], color=BLUE, height=0.55)
    for i, (n, r) in enumerate(zip(st["users"], st["drop_off_rate"])):
        axes2[1].text(r + 0.01, i, f"{r:.0%}  (n={n:,})", va="center", color=TEXT2, fontsize=8.5)
    axes2[1].set(title="Drop-off rate by user segment", xlabel="Share with no visit in next 28 days", xlim=(0, 1))
    axes2[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes2[1].grid(axis="y", visible=False)
    fig.savefig(FIGS / "model_lift_and_segments.png")
    plt.close(fig)

    (REPORTS / "metrics_model.json").write_text(json.dumps(results, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.2))
    fig.subplots_adjust(wspace=0.85)
    names = list(sets)
    vals = [compare[n]["roc_auc"] for n in names]
    axes[0].barh(names[::-1], vals[::-1], color=[BLUE, AQUA, ORANGE, GRAY], height=0.55)
    for i, v in enumerate(vals[::-1]):
        axes[0].text(v + 0.005, i, f"{v:.3f}", va="center", color=TEXT2, fontsize=9)
    axes[0].set(title="ROC-AUC by feature set", xlim=(0.5, 1.0), xlabel="ROC-AUC (all users, test)")
    axes[0].grid(axis="y", visible=False)

    tiers = list(by_tier)
    x = np.arange(len(tiers))
    axes[1].bar(x - 0.2, [by_tier[t]["auc_comments_only"] or 0 for t in tiers], 0.38, color=GRAY, label="Comments only")
    axes[1].bar(x + 0.2, [by_tier[t]["auc_all_signals"] or 0 for t in tiers], 0.38, color=BLUE, label="All signals")
    axes[1].set_xticks(x, [f"{t}\n(n={by_tier[t]['users']:,})" for t in tiers], fontsize=8.5)
    axes[1].set(title="ROC-AUC by user tier", ylim=(0.4, 1.0), ylabel="ROC-AUC")
    axes[1].axhline(0.5, color=TEXT2, lw=0.8, ls="--")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(axis="x", visible=False)

    top = imp.head(10)[::-1]
    axes[2].barh(top.index, top.values, color=BLUE, height=0.6)
    axes[2].set(title="Top drop-off drivers", xlabel="Mean |SHAP| (log-odds)")
    axes[2].grid(axis="y", visible=False)
    fig.savefig(FIGS / "model_feature_sets_tiers_drivers.png")
    plt.close(fig)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
