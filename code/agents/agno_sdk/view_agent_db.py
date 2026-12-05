"""
Inspect what an Agno agent stored in its SQLite database (sessions, runs, traces, spans).

From the agents/ directory:

    uv run python -m agno_sdk.view_agent_db tmp/agents.db                  # tables, latest sessions and traces
    uv run python -m agno_sdk.view_agent_db tmp/agents.db sessions         # sessions and their runs
    uv run python -m agno_sdk.view_agent_db tmp/agents.db traces -n 20     # latest traces
    uv run python -m agno_sdk.view_agent_db tmp/agents.db trace <trace_id> # span tree of one trace

Or from code:

    from agno_sdk.view_agent_db import show_sessions
    show_sessions(SqliteDb(db_file="tmp/qa_agent.db"))
"""

import argparse
import sqlite3
import sys
from pathlib import Path

from agno.db.sqlite import SqliteDb


def show_tables(db_file: str) -> None:
    con = sqlite3.connect(db_file)
    names = [r[0] for r in con.execute(
        "select name from sqlite_master where type='table' order by name")]
    print("== tables ==")
    for n in names:
        print(f"  {n:30s} {con.execute(f'select count(*) from {n}').fetchone()[0]} rows")


def show_sessions(db: SqliteDb, limit: int = 10) -> None:
    print("== sessions ==")
    for s in db.get_sessions(limit=limit, sort_by="updated_at", sort_order="desc"):
        name = s.agent_id or getattr(s, "team_id", None) or getattr(s, "workflow_id", None)
        print(f"session {s.session_id}  component={name}  runs={len(s.runs or [])}")
        for r in s.runs or []:
            tools = [t.tool_name for t in (getattr(r, "tools", None) or [])]
            question = getattr(r.input, "input_content", r.input)
            print(f"  run {r.run_id[:8]}  input={str(question)[:60]!r}")
            print(f"    tools={tools or 'none'}")
            print(f"    content={str(r.content)[:100]!r}")


def show_traces(db: SqliteDb, limit: int = 10) -> None:
    print("== traces (latest first) ==")
    traces, total = db.get_traces(limit=limit)
    print(f"{total} total")
    for t in traces:
        print(f"  {t.trace_id}  {t.name}  {t.start_time:%Y-%m-%d %H:%M:%S}  "
              f"{t.duration_ms / 1000:.1f}s  spans={t.total_spans}  errors={t.error_count}  session={t.session_id}")


def show_trace(db: SqliteDb, trace_id: str) -> None:
    print(f"== spans of {trace_id} ==")
    for s in sorted(db.get_spans(trace_id=trace_id), key=lambda s: s.start_time):
        indent = "  " if s.parent_span_id else ""
        print(f"{indent}{s.name:35s} {s.span_kind:10s} {s.status_code}")


def main() -> None:
    p = argparse.ArgumentParser(description="View the content of an Agno SQLite database.")
    p.add_argument("db_file", help="path to the SQLite file, e.g. tmp/agents.db")
    p.add_argument("command", nargs="?", default="all", choices=["all", "tables", "sessions", "traces", "trace"])
    p.add_argument("trace_id", nargs="?", help="required for the 'trace' command")
    p.add_argument("-n", "--limit", type=int, default=None, help="max sessions/traces to show")
    args = p.parse_args()

    if not Path(args.db_file).exists():
        sys.exit(f"database not found: {args.db_file}")
    if args.command == "trace" and not args.trace_id:
        p.error("the 'trace' command needs a trace_id")

    db = SqliteDb(db_file=args.db_file)
    if args.command == "tables":
        show_tables(args.db_file)
    elif args.command == "sessions":
        show_sessions(db, args.limit or 10)
    elif args.command == "traces":
        show_traces(db, args.limit or 10)
    elif args.command == "trace":
        show_trace(db, args.trace_id)
    else:
        show_tables(args.db_file)
        show_sessions(db, args.limit or 3)
        show_traces(db, args.limit or 5)


if __name__ == "__main__":
    main()
