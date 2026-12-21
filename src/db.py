"""Shared connection to the combined dataset (comment-level table)."""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
COMBINED = ROOT / "data" / "combined"


def connect():
    con = duckdb.connect()
    con.execute(f"CREATE VIEW comments AS SELECT * FROM read_parquet('{COMBINED / 'comments.parquet'}')")
    return con
