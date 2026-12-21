"""Activity that public Reddit data doesn't include: visits, sessions, post views, votes given,
posts, subreddit joins, and lurkers (users who read but never comment).

Generated around the real comments so they form one dataset: every commenter "visits" on the
days they really commented. All assumptions are in ASSUMPTIONS below.
"""
import numpy as np
import pandas as pd

from db import connect

N_DAYS = 122

ASSUMPTIONS = {
    "lurkers_per_commenter": 4,
    "latent_engagement": "each user has a hidden engagement level e in [0, 1] that drives all of their behavior",
    "lurker_engagement_beta": [1.5, 4.0],
    "commenter_engagement": "2 x (real comment days / days in active span) + noise, clipped to [0.05, 0.95]",
    "daily_visit_prob": "lurkers 0.03 + 0.5e; commenters 0.10 + 0.6e on non-comment days",
    "lifetime_after_start_days": "lurkers exponential(mean 25 + 200e)",
    "commenter_visits_after_last_comment_days": "exponential(mean 5 + 40e); commenters active in the last 28 days are assumed still around at the end",
    "activity_tapers_before_leaving": "visit probability falls to 40% of normal over a user's last 21 days (only if they leave inside the window)",
    "lurker_share_starting_before_window": 0.45,
    "sessions_per_visit_day": "1 + Poisson(0.3 + 1.2e)",
    "post_views_per_session": "Poisson(8 + 10e)",
    "never_vote_prob": "lurkers 0.7 - 0.6e; commenters 0.3 - 0.25e",
    "vote_rate_per_view": "Beta(1, 12) x (0.5 + 2e)",
    "post_prob_per_comment_day": "0.02 + 0.06 x (1 - reply share)",
    "lurker_post_prob_per_visit_day": 0.001,
    "subreddit_join_prob_per_visit_day": "0.003 + 0.03e",
    "post_score": "lognormal(mean log 1.5, sd 1.2)",
}


def _visit_days(rng, start, end, p, days_all, leaves=True):
    """Visits between start and end. If the user really leaves inside the data window, activity
    tapers over their last 21 days; users still active when the data ends get no taper
    (otherwise the end of the data would look like a mass exodus)."""
    window = days_all[start:end + 1]
    if len(window) == 0:
        return window
    taper = 0.4 + 0.6 * np.minimum(1, (end - window) / 21) if leaves else np.ones(len(window))
    return window[rng.random(len(window)) < p * taper]


def simulate(rng):
    con = connect()
    real = con.execute("""
        SELECT author, day, COUNT(*) AS comments, SUM(score) AS comment_score, AVG(is_reply) AS reply_share
        FROM comments WHERE author_deleted = 0 GROUP BY 1, 2""").df()
    users = real.groupby("author").agg(first=("day", "min"), last=("day", "max"),
                                       comment_days=("day", "nunique"), reply_share=("reply_share", "mean"))
    rows = []
    days_all = np.arange(N_DAYS)

    # --- commenters: visit on every real comment day, plus simulated reading-only days
    real_by_user = {a: g for a, g in real.groupby("author")}
    for uid, (author, u) in enumerate(users.iterrows()):
        g = real_by_user[author]
        span = max(1, u["last"] - u["first"] + 1)
        e = float(np.clip(2 * u["comment_days"] / max(span, 7) + rng.normal(0, 0.1), 0.05, 0.95))
        start = int(max(0, u["first"] - rng.integers(0, 15)))
        # commenters active in the last 4 weeks may well keep commenting after June (unobserved),
        # so they are treated as still around at the end of the data
        if u["last"] >= N_DAYS - 28:
            end, leaves = N_DAYS - 1, False
        else:
            raw_end = u["last"] + rng.exponential(5 + 40 * e)
            end, leaves = int(min(N_DAYS - 1, raw_end)), raw_end < N_DAYS - 1
        visit_days = np.union1d(_visit_days(rng, start, end, 0.10 + 0.6 * e, days_all, leaves), g["day"].values)
        vote_rate = 0 if rng.random() < 0.3 - 0.25 * e else rng.beta(1, 12) * (0.5 + 2 * e)
        post_p = 0.02 + 0.06 * (1 - u["reply_share"])
        cm = dict(zip(g["day"], g["comments"]))
        cs = dict(zip(g["day"], g["comment_score"]))
        for d in visit_days:
            c = cm.get(d, 0)
            rows.append((f"c{uid}", "commenter", d, c, cs.get(d, 0), int(c > 0 and rng.random() < post_p), e, vote_rate))

    # --- lurkers: never comment in the real data, so they are fully simulated
    n_lurk = ASSUMPTIONS["lurkers_per_commenter"] * len(users)
    for i in range(n_lurk):
        e = rng.beta(*ASSUMPTIONS["lurker_engagement_beta"])
        start = 0 if rng.random() < ASSUMPTIONS["lurker_share_starting_before_window"] else int(rng.integers(0, N_DAYS))
        raw_end = start + rng.exponential(25 + 200 * e)
        end, leaves = int(min(N_DAYS - 1, raw_end)), raw_end < N_DAYS - 1
        vote_rate = 0 if rng.random() < 0.7 - 0.6 * e else rng.beta(1, 12) * (0.5 + 2 * e)
        for d in _visit_days(rng, start, end, 0.03 + 0.5 * e, days_all, leaves):
            rows.append((f"l{i}", "lurker", d, 0, 0, int(rng.random() < 0.001), e, vote_rate))

    df = pd.DataFrame(rows, columns=["user_id", "user_source", "day", "comments", "comment_score",
                                     "posts", "e", "vote_rate"])
    n = len(df)
    df["sessions"] = 1 + rng.poisson(0.3 + 1.2 * df["e"])
    df["post_views"] = rng.poisson((8 + 10 * df["e"]) * df["sessions"])
    df["votes_given"] = rng.binomial(df["post_views"], np.clip(df["vote_rate"], 0, 1))
    df["subreddit_joins"] = (rng.random(n) < 0.003 + 0.03 * df["e"]).astype(int)
    df["post_score"] = np.where(df["posts"] > 0, np.round(rng.lognormal(1.5, 1.2, n)), 0)
    df["votes_received"] = df["comment_score"] + df["post_score"]
    df["comments_are_real"] = (df["user_source"] == "commenter")
    # the hidden engagement level is NOT saved: a model must infer it from behavior
    return df.drop(columns=["e", "vote_rate"])
