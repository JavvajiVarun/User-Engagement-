"""STEP 1: build the single combined dataset and check its quality.

  1. Load the Reddit comments (Arctic Shift archive, Mar-Jun 2008) and check them.
  2. Add the activity public data doesn't include (visits, sessions, views, votes given,
     posts, joins, lurkers) from src/simulate_activity.py, around the real comments.
  3. Check the combined dataset.

Output: data/combined/comments.parquet        one row per comment
        data/combined/user_day_events.parquet one row per user per day visited
        reports/data_quality.json             every check and its result
"""
import json
from pathlib import Path

import duckdb
import numpy as np

from simulate_activity import ASSUMPTIONS, simulate

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, REPORTS = ROOT / "data" / "raw", ROOT / "data" / "combined", ROOT / "reports"
SEED = 7
START = "2008-03-01"
EXPECTED_MONTHS = ["2008-03", "2008-04", "2008-05", "2008-06"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    con = duckdb.connect()
    con.execute(f"CREATE VIEW raw AS SELECT * FROM read_parquet('{RAW}/*.parquet', filename = true)")

    q = lambda sql: con.execute(sql).fetchall()  # noqa: E731
    checks = {}

    # 1. completeness: rows per shard, every month present, no missing days
    checks["rows_per_file"] = {f.split("/")[-1]: n for f, n in q("SELECT filename, COUNT(*) FROM raw GROUP BY 1 ORDER BY 1")}
    months = [m for (m,) in q("SELECT DISTINCT strftime(created_at, '%Y-%m') FROM raw ORDER BY 1")]
    checks["months_found"] = months
    checks["all_expected_months_present"] = months == EXPECTED_MONTHS
    n_days = q("SELECT COUNT(DISTINCT CAST(created_at AS DATE)) FROM raw")[0][0]
    checks["days_with_data"] = n_days
    checks["expected_days"] = 122
    lo, hi = q("SELECT MIN(n), MAX(n) FROM (SELECT CAST(created_at AS DATE) d, COUNT(*) n FROM raw GROUP BY 1)")[0]
    checks["comments_per_day_min_max"] = [lo, hi]

    # 2. uniqueness and nulls
    total, distinct_ids = q("SELECT COUNT(*), COUNT(DISTINCT id) FROM raw")[0]
    checks["total_comments"] = total
    checks["duplicate_comment_ids"] = total - distinct_ids
    for col in ["id", "author", "subreddit", "created_at", "link_id", "parent_id", "score"]:
        checks[f"null_{col}"] = q(f"SELECT COUNT(*) FROM raw WHERE {col} IS NULL")[0][0]

    # 3. deleted content (cannot be attributed to a user)
    checks["deleted_author_share"] = round(q("SELECT AVG(CASE WHEN author = '[deleted]' THEN 1 ELSE 0 END) FROM raw")[0][0], 4)
    checks["deleted_body_share"] = round(q("SELECT AVG(CASE WHEN body = '[deleted]' THEN 1 ELSE 0 END) FROM raw")[0][0], 4)

    # 4. timestamps consistent and inside the window
    checks["created_at_mismatch_with_created_utc"] = q(
        "SELECT COUNT(*) FROM raw WHERE epoch(created_at) <> created_utc")[0][0]
    checks["outside_window"] = q(
        "SELECT COUNT(*) FROM raw WHERE created_at < TIMESTAMP '2008-03-01' OR created_at >= TIMESTAMP '2008-07-01'")[0][0]

    # 5. replies pointing to a parent comment inside the data (thread integrity)
    checks["reply_share"] = round(q("SELECT AVG(CASE WHEN parent_id LIKE 't1_%' THEN 1 ELSE 0 END) FROM raw")[0][0], 4)

    # 6. possible bots / extreme posters: more than 150 comments in a single day
    heavy = q("""SELECT author, MAX(n) FROM (
                   SELECT author, CAST(created_at AS DATE) d, COUNT(*) n FROM raw
                   WHERE author <> '[deleted]' GROUP BY 1, 2) GROUP BY 1 HAVING MAX(n) > 150""")
    checks["authors_over_150_comments_in_a_day"] = len(heavy)
    checks["score_range"] = list(q("SELECT MIN(score), MAX(score) FROM raw")[0])

    con.execute(f"""
        COPY (
          SELECT id, author, subreddit, score, created_at, created_utc, body_length, link_id, parent_id,
                 CASE WHEN parent_id LIKE 't1_%' THEN 1 ELSE 0 END AS is_reply,
                 CASE WHEN author = '[deleted]' THEN 1 ELSE 0 END AS author_deleted,
                 datediff('day', TIMESTAMP '{START}', created_at) AS day,
                 datediff('day', TIMESTAMP '{START}', created_at) // 7 AS week
          FROM (SELECT DISTINCT ON (id) * FROM raw)
        ) TO '{OUT / "comments.parquet"}' (FORMAT parquet)""")

    # ---- add the activity public data doesn't include, then check the combined table
    ev = simulate(np.random.default_rng(SEED))
    real_comments = q("SELECT COUNT(*) FROM raw WHERE author <> '[deleted]'")[0][0]
    combined = {
        "users": int(ev["user_id"].nunique()),
        "commenters": int(ev.loc[ev["user_source"] == "commenter", "user_id"].nunique()),
        "lurkers": int(ev.loc[ev["user_source"] == "lurker", "user_id"].nunique()),
        "user_day_rows": int(len(ev)),
        "duplicate_user_days": int(ev.duplicated(["user_id", "day"]).sum()),
        "negative_values": int((ev[["sessions", "post_views", "votes_given", "comments", "posts", "subreddit_joins"]] < 0).sum().sum()),
        "votes_given_more_than_posts_viewed": int((ev["votes_given"] > ev["post_views"]).sum()),
        "days_outside_window": int((~ev["day"].between(0, 121)).sum()),
        "comments_in_table_equal_comments_from_known_authors": bool(int(ev["comments"].sum()) == real_comments),
    }
    checks["combined_table"] = combined
    checks["simulation_assumptions"] = ASSUMPTIONS
    ev.to_parquet(OUT / "user_day_events.parquet", index=False)

    (REPORTS / "data_quality.json").write_text(json.dumps(checks, indent=2, default=str))
    print(json.dumps({k: v for k, v in checks.items() if k != "simulation_assumptions"}, indent=2, default=str))


if __name__ == "__main__":
    main()
