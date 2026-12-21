"""Platform engagement metrics: DAU / WAU / MAU, stickiness, DAU by definition,
and weekly cohort retention. "Active" = visited that day.
"""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from plot_style import AQUA, BLUE, GRAY, ORANGE, TEXT2, YELLOW, plt

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data" / "combined" / "user_day_events.parquet"
REPORTS, FIGS, DASH = ROOT / "reports", ROOT / "reports" / "figures", ROOT / "reports" / "dashboard_data"
START = pd.Timestamp("2008-03-01")


def main():
    for d in [FIGS, DASH]:
        d.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{EVENTS}')")

    daily = con.execute("""
        WITH days AS (SELECT DISTINCT day AS d FROM ev),
        dau AS (SELECT day AS d, COUNT(*) AS dau_visit,
                       SUM(CASE WHEN votes_given > 0 THEN 1 ELSE 0 END) AS dau_vote,
                       SUM(CASE WHEN comments > 0 THEN 1 ELSE 0 END) AS dau_comment,
                       SUM(CASE WHEN posts > 0 THEN 1 ELSE 0 END) AS dau_post,
                       SUM(sessions) AS sessions, SUM(post_views) AS post_views,
                       SUM(votes_given) AS votes, SUM(comments) AS comments
                FROM ev GROUP BY day),
        wau AS (SELECT days.d, COUNT(DISTINCT user_id) AS wau FROM days JOIN ev ON ev.day BETWEEN days.d - 6 AND days.d
                WHERE days.d >= 6 GROUP BY days.d),
        mau AS (SELECT days.d, COUNT(DISTINCT user_id) AS mau FROM days JOIN ev ON ev.day BETWEEN days.d - 27 AND days.d
                WHERE days.d >= 27 GROUP BY days.d)
        SELECT dau.*, wau.wau, mau.mau FROM dau LEFT JOIN wau USING (d) LEFT JOIN mau USING (d) ORDER BY d""").df()
    daily["stickiness_dau_mau"] = daily["dau_visit"] / daily["mau"]
    daily["date"] = START + pd.to_timedelta(daily["d"], unit="D")
    daily.to_csv(DASH / "daily_engagement.csv", index=False)

    # weekly cohorts by first visit; weeks 0-1 are warm-up (those users may have been active before March)
    coh = con.execute("""
        WITH f AS (SELECT user_id, MIN(day) // 7 AS cw FROM ev GROUP BY 1),
             a AS (SELECT DISTINCT user_id, day // 7 AS w FROM ev)
        SELECT f.cw, a.w - f.cw AS k, COUNT(*) AS users FROM f JOIN a USING (user_id)
        WHERE f.cw BETWEEN 2 AND 14 GROUP BY 1, 2""").df()
    size = coh[coh["k"] == 0].set_index("cw")["users"]
    coh["retention"] = coh["users"] / coh["cw"].map(size)
    ret = coh.pivot(index="cw", columns="k", values="retention")
    for cw in ret.index:
        for k in ret.columns:
            if cw + k > 16:
                ret.loc[cw, k] = np.nan
    ret = ret.loc[:, :8]
    ret.to_csv(DASH / "cohort_retention.csv")

    full = daily.dropna(subset=["mau"])
    wd = daily.assign(dow=daily["date"].dt.day_name()).groupby("dow")["dau_visit"].mean()
    curve = ret.mean(axis=0)
    metrics = {
        "note": "Active = visited at least once that day.",
        "avg_dau": round(float(daily["dau_visit"].mean()), 0),
        "avg_wau": round(float(daily["wau"].mean()), 0),
        "avg_mau": round(float(full["mau"].mean()), 0),
        "avg_stickiness_dau_mau": round(float(full["stickiness_dau_mau"].mean()), 4),
        "avg_dau_by_definition": {k: round(float(daily[k].mean()), 0) for k in ["dau_visit", "dau_vote", "dau_comment", "dau_post"]},
        "share_of_daily_visitors_who_comment": round(float(daily["dau_comment"].mean() / daily["dau_visit"].mean()), 4),
        "avg_sessions_per_visitor_day": round(float(daily["sessions"].sum() / daily["dau_visit"].sum()), 3),
        "avg_post_views_per_visitor_day": round(float(daily["post_views"].sum() / daily["dau_visit"].sum()), 2),
        "weekday_vs_weekend_dau": round(float(wd.drop(["Saturday", "Sunday"]).mean() / wd[["Saturday", "Sunday"]].mean()), 3),
        "cohort_sizes": {int(k): int(v) for k, v in size.items()},
        "avg_retention_by_week": {int(k): round(float(v), 4) for k, v in curve.items()},
    }
    (REPORTS / "metrics_engagement.json").write_text(json.dumps(metrics, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.subplots_adjust(wspace=0.3)
    axes[0].plot(daily["date"], daily["dau_visit"], color=BLUE, lw=1.5, label="DAU (visited)")
    axes[0].plot(daily["date"], daily["wau"], color=ORANGE, label="WAU (7-day)")
    axes[0].plot(daily["date"], daily["mau"], color=GRAY, label="MAU (28-day)")
    axes[0].set(title="Active users", ylabel="Users")
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    axes[0].set_ylim(0, daily["mau"].max() * 1.4)
    axes[0].legend(loc="upper left", fontsize=8.5, ncol=3)
    labels = {"dau_visit": "Visited", "dau_vote": "Voted", "dau_comment": "Commented", "dau_post": "Posted"}
    for (k, lab), c in zip(labels.items(), [BLUE, AQUA, ORANGE, YELLOW]):
        axes[1].plot(daily["date"], daily[k], color=c, lw=1.6, label=lab)
    axes[1].set(title="Daily active users by definition", ylabel="Users")
    axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    axes[1].legend(loc="upper right", fontsize=8.5, ncol=2)
    axes[1].set_ylim(0, daily["dau_visit"].max() * 1.3)
    for a in axes:
        a.tick_params(axis="x", rotation=30)
    fig.savefig(FIGS / "dau_wau_mau.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    data = ret.values.astype(float)
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=0.8, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if data[i, j] > 0.5 else TEXT2)
    ax.set_yticks(range(len(ret.index)),
                  [(START + pd.Timedelta(weeks=int(w))).strftime("%b %d") + f"  (n={size[w]:,})" for w in ret.index], fontsize=8)
    ax.set_xticks(range(ret.shape[1]), [str(c) for c in ret.columns])
    ax.set(title="Weekly cohort retention: % of new users who visit N weeks later",
           xlabel="Weeks since first visit", ylabel="Cohort (week first seen)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03, format=lambda v, _: f"{v:.0%}")
    fig.savefig(FIGS / "cohort_retention.png")
    plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
