"""User tiers: each month, every active user is placed by the deepest action they took
(Creator = posted, Commenter, Voter, Lurker = only visited), and month-to-month movement.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from plot_style import AQUA, BLUE, ORANGE, TEXT2, YELLOW, plt

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data" / "combined" / "user_day_events.parquet"
REPORTS, FIGS = ROOT / "reports", ROOT / "reports" / "figures"


def tier(g):
    if g["posts"] > 0:
        return "Creator"
    if g["comments"] > 0:
        return "Commenter"
    if g["votes_given"] > 0:
        return "Voter"
    return "Lurker"


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(EVENTS)

    ev["month"] = np.select([ev["day"] < 31, ev["day"] < 61, ev["day"] < 92], ["Mar", "Apr", "May"], "Jun")
    monthly = ev.groupby(["month", "user_id"])[["posts", "comments", "votes_given", "sessions", "post_views"]].sum()
    monthly["tier"] = monthly.apply(tier, axis=1)
    tiers = monthly["tier"].unstack(0)
    order = ["Creator", "Commenter", "Voter", "Lurker"]
    mix = tiers.apply(lambda s: s.value_counts(normalize=True)).reindex(order)[["Mar", "Apr", "May", "Jun"]]

    trans = []
    for a, b in [("Apr", "May"), ("May", "Jun")]:
        t = tiers[[a, b]].fillna("Inactive")
        t = t[t[a] != "Inactive"]
        trans.append(pd.crosstab(t[a], t[b], normalize="index"))
    tm = (trans[0] + trans[1]) / 2
    tm = tm.reindex(index=order, columns=order + ["Inactive"]).fillna(0)

    users = ev.groupby("user_id").agg(src=("user_source", "first"))
    results = {
        "users": {"commenters": int((users["src"] == "commenter").sum()),
                  "lurkers": int((users["src"] == "lurker").sum())},
        "tier_mix_by_month": mix.round(4).to_dict(),
        "tier_transition_avg_apr_may_jun": tm.round(4).to_dict(orient="index"),
    }
    (REPORTS / "metrics_tiers.json").write_text(json.dumps(results, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.subplots_adjust(wspace=0.7)
    bottom = np.zeros(mix.shape[1])
    for t, c in zip(order, [YELLOW, ORANGE, AQUA, BLUE]):
        axes[0].bar(mix.columns, mix.loc[t], bottom=bottom, color=c, width=0.6, label=t, edgecolor="white", linewidth=2)
        bottom += mix.loc[t].values
    axes[0].set(title="Monthly user tiers (deepest action that month)", ylabel="Share of monthly active users", ylim=(0, 1))
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5, reverse=True)
    axes[0].grid(axis="x", visible=False)
    data = tm.values
    axes[1].imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            axes[1].text(j, i, f"{data[i, j]:.0%}", ha="center", va="center", fontsize=8.5,
                         color="white" if data[i, j] > 0.55 else TEXT2)
    axes[1].set_xticks(range(len(tm.columns)), tm.columns, fontsize=8.5)
    axes[1].set_yticks(range(len(tm.index)), tm.index, fontsize=8.5)
    axes[1].set(title="Where users go next month", xlabel="Tier next month", ylabel="Tier this month")
    axes[1].grid(False)
    fig.savefig(FIGS / "user_tiers.png")
    plt.close(fig)
    print(json.dumps({k: v for k, v in results.items() if k != "assumptions"}, indent=2))


if __name__ == "__main__":
    main()
