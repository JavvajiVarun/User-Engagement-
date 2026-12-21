"""Product question: do new users come back more if someone replies to their first comment?

This is a classic engagement question (it drives features like reply notifications and
"welcome" nudges). It's observational, so we compare like with like:

  Population : users first seen on day 14+ (so their "first comment" is probably really their
               first in a while) and early enough to observe 30 days after it.
  Treatment  : their first comment received >= 1 reply from someone else within 48 hours.
  Outcome    : they comment again 3-30 days after their first comment (after the 48h window,
               so replying back to the reply doesn't count).
  Controls   : subreddit, top-level vs reply, comment length, hour, weekday, final comment
               score (a proxy for quality), and how many comments they wrote on day one.
  Estimates  : (1) naive difference, (2) logistic regression with controls (average marginal
               effect), (3) 1:1 propensity-score matching. Bootstrap CI on the matched estimate.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from db import connect
from plot_style import BLUE, GRAY, ORANGE, TEXT2, plt

ROOT = Path(__file__).resolve().parents[1]
REPORTS, FIGS = ROOT / "reports", ROOT / "reports" / "figures"
SEED = 42

SQL = """
WITH firsts AS (
  SELECT * FROM (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY author ORDER BY created_utc, id) AS rn
    FROM comments WHERE author_deleted = 0)
  WHERE rn = 1 AND day BETWEEN 14 AND 91
),
replies AS (
  SELECT f.author, COUNT(*) AS replies_48h
  FROM firsts f JOIN comments c ON c.parent_id = 't1_' || f.id
  WHERE c.author <> f.author AND c.created_utc - f.created_utc <= 172800
  GROUP BY f.author
),
day_one AS (
  SELECT f.author, COUNT(*) AS comments_day_one
  FROM firsts f JOIN comments c ON c.author = f.author
  WHERE c.created_utc - f.created_utc BETWEEN 0 AND 86399
  GROUP BY f.author
),
returned AS (
  SELECT DISTINCT f.author
  FROM firsts f JOIN comments c ON c.author = f.author
  WHERE c.created_utc - f.created_utc BETWEEN 3 * 86400 AND 30 * 86400
)
SELECT f.author, f.subreddit, f.is_reply, f.body_length, f.score, f.created_at,
       COALESCE(r.replies_48h, 0) AS replies_48h,
       d.comments_day_one,
       CASE WHEN ret.author IS NOT NULL THEN 1 ELSE 0 END AS returned
FROM firsts f
LEFT JOIN replies r ON f.author = r.author
LEFT JOIN day_one d ON f.author = d.author
LEFT JOIN returned ret ON f.author = ret.author
ORDER BY f.author
"""


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    df = connect().execute(SQL).df()
    df["got_reply"] = (df["replies_48h"] > 0).astype(int)
    top = df["subreddit"].value_counts().index[:10]
    df["sub"] = np.where(df["subreddit"].isin(top), df["subreddit"], "other")
    df["log_len"] = np.log1p(df["body_length"])
    df["score_c"] = df["score"].clip(-10, 50)
    df["hour"] = df["created_at"].dt.hour
    df["weekday"] = df["created_at"].dt.dayofweek
    df["log_day1"] = np.log1p(df["comments_day_one"])

    naive = df.groupby("got_reply")["returned"].mean()

    # (2) regression adjustment
    fit = smf.logit("returned ~ got_reply + C(sub) + is_reply + log_len + score_c + C(hour // 6) "
                    "+ C(weekday >= 5) + log_day1", data=df).fit(disp=0)
    ame = fit.get_margeff(at="overall").summary_frame()
    ame_row = ame.loc["got_reply"]

    # (3) propensity-score matching
    X = pd.get_dummies(df[["sub", "is_reply", "log_len", "score_c", "hour", "weekday", "log_day1"]],
                       columns=["sub"], drop_first=True).astype(float)
    ps = LogisticRegression(max_iter=3000).fit(X, df["got_reply"]).predict_proba(X)[:, 1]
    logit = np.log(ps / (1 - ps))
    t_idx, c_idx = np.where(df["got_reply"] == 1)[0], np.where(df["got_reply"] == 0)[0]
    dist, pos = NearestNeighbors(n_neighbors=1).fit(logit[c_idx, None]).kneighbors(logit[t_idx, None])
    keep = dist[:, 0] <= 0.2 * logit.std()
    mt, mc = t_idx[keep], c_idx[pos[keep, 0]]
    y = df["returned"].values
    matched = y[mt].mean() - y[mc].mean()
    rng = np.random.default_rng(SEED)
    boots = [y[mt[i]].mean() - y[mc[i]].mean() for i in (rng.integers(0, len(mt), len(mt)) for _ in range(1000))]
    lo, hi = np.percentile(boots, [2.5, 97.5])

    def smd(col):
        a, b = df[col].values[mt], df[col].values[mc]
        sd = np.sqrt((df.loc[df.got_reply == 1, col].var() + df.loc[df.got_reply == 0, col].var()) / 2)
        before = (df.loc[df.got_reply == 1, col].mean() - df.loc[df.got_reply == 0, col].mean()) / sd
        return {"before": round(float(before), 3), "after": round(float((a.mean() - b.mean()) / sd), 3)}

    results = {
        "new_users_analyzed": int(len(df)),
        "share_whose_first_comment_got_a_reply_48h": round(float(df["got_reply"].mean()), 4),
        "return_rate_got_reply": round(float(naive[1]), 4),
        "return_rate_no_reply": round(float(naive[0]), 4),
        "naive_difference_pp": round(float((naive[1] - naive[0]) * 100), 2),
        "regression_adjusted_effect_pp": round(float(ame_row["dy/dx"] * 100), 2),
        "regression_ci95_pp": [round(float(ame_row["Conf. Int. Low"] * 100), 2),
                               round(float(ame_row["Cont. Int. Hi."] * 100), 2)],
        "matched_effect_pp": round(float(matched * 100), 2),
        "matched_ci95_pp": [round(float(lo * 100), 2), round(float(hi * 100), 2)],
        "matched_pairs": int(keep.sum()),
        "balance_smd": {c: smd(c) for c in ["log_len", "score_c", "log_day1", "is_reply"]},
        "relative_lift_matched": round(float(matched / y[mc].mean()), 4),
    }
    by_n = df.assign(r=df["replies_48h"].clip(upper=3)).groupby("r")["returned"].agg(["mean", "size"])
    results["return_rate_by_replies_received"] = {("3+" if k == 3 else str(int(k))): {"return_rate": round(float(v["mean"]), 4), "users": int(v["size"])}
                                                  for k, v in by_n.iterrows()}
    # follow-up experiment: how many new users per arm to confirm the effect with an A/B test?
    base = float(naive[0])
    results["ab_test_sample_size_per_arm"] = {
        f"+{d} pp": int(np.ceil(NormalIndPower().solve_power(abs(proportion_effectsize(base + d / 100, base)),
                                                                 alpha=0.05, power=0.8)))
        for d in [1, 2, 3]}
    (REPORTS / "metrics_reply_effect.json").write_text(json.dumps(results, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1]})
    fig.subplots_adjust(wspace=0.55)
    labels = [k + (" reply" if k == "1" else " replies") for k in results["return_rate_by_replies_received"]]
    vals = [v["return_rate"] for v in results["return_rate_by_replies_received"].values()]
    axes[0].bar(labels, vals, color=BLUE, width=0.6)
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.01, f"{v:.0%}", ha="center", color=TEXT2, fontsize=9)
    axes[0].set(title="Return rate by replies to first comment",
                ylabel="Commented again within 3-30 days", ylim=(0, max(vals) * 1.25))
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].grid(axis="x", visible=False)
    est = [("Naive", results["naive_difference_pp"], None, GRAY),
           ("Regression-adjusted", results["regression_adjusted_effect_pp"], results["regression_ci95_pp"], ORANGE),
           ("Propensity-matched", results["matched_effect_pp"], results["matched_ci95_pp"], BLUE)]
    for i, (n, v, ci, c) in enumerate(est):
        axes[1].barh(i, v, color=c, height=0.5)
        if ci:
            axes[1].errorbar(v, i, xerr=[[v - ci[0]], [ci[1] - v]], color=TEXT2, capsize=3, lw=1)
        axes[1].text(v + 0.4, i + 0.28, f"+{v:.1f} pp", color=TEXT2, fontsize=9)
    axes[1].set_yticks(range(3), [e[0] for e in est])
    axes[1].invert_yaxis()
    axes[1].set(title="Effect of getting a reply", xlabel="Increase in return rate (pp)")
    axes[1].grid(axis="y", visible=False)
    fig.savefig(FIGS / "reply_effect.png")
    plt.close(fig)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
