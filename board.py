#!/usr/bin/env python3
"""Board-stat SQL templates + verbatim report arithmetic.

This module holds no DB credentials. Templates emit SQL plus the exact
board-query command for the operator's own read-only query tool
(BOARD_QUERY_CMD, default "board-query"). Execution happens only when
BOARD_QUERY_BIN is configured, argv-only (no shell), allowlisted
boards (STATS_MCP_BOARDS, comma-separated, default "default"), 5s
timeout. Default: no execution; callers pass counts/rows in.
"""
import json
import os
import re
import subprocess

from core import StatsError, fmt, num

def _boards():
    raw = os.environ.get("STATS_MCP_BOARDS", "default")
    boards = tuple(b.strip() for b in raw.split(",") if b.strip())
    return boards or ("default",)
_SAFE = re.compile(r"^[A-Za-z0-9 _.\-]{1,80}$")

TEMPLATES = {
    "counts_by_status":
        "select status, count(*) as n from tasks group by status order by status",
    "counts_by_assignee":
        "select coalesce(assignee,'(unassigned)') as assignee, count(*) as n "
        "from tasks group by 1 order by n desc, assignee",
    "counts_by_project":
        "select coalesce(project,'(none)') as project, count(*) as n "
        "from tasks group by 1 order by n desc, project",
    "done_open":
        "select count(*) filter (where status='done') as done, "
        "count(*) filter (where status<>'done') as open, count(*) as total "
        "from tasks",
    "open_by_status":
        "select status, count(*) as n from tasks where status<>'done' "
        "group by status order by status",
    "decisions_by_owner":
        "select coalesce(assignee,'(unassigned)') as owner, count(*) as n "
        "from tasks where status<>'done' and labels::text like '%decision%' "
        "group by 1 order by n desc, owner",
    "aging_open":
        "select id, status, assignee, created_at from tasks "
        "where status<>'done' order by created_at asc limit 50",
}


def _board(board):
    boards = _boards()
    if board is None:
        board = boards[0]
    if board not in boards:
        raise StatsError(f"board must be one of {list(boards)}")
    if not _SAFE.match(str(board)):
        raise StatsError("board contains disallowed characters")
    return board


def board_template(template, board=None, project=None):
    board = _board(board)
    if template not in TEMPLATES:
        raise StatsError(f"template must be one of {sorted(TEMPLATES)}")
    sql = TEMPLATES[template]
    if project is not None:
        if not _SAFE.match(str(project)):
            raise StatsError("project contains disallowed characters")
        where = f"project = '{project}'"
        sql = sql.replace(" from tasks where ", f" from tasks where {where} and ") \
            if " where " in sql else \
            sql.replace(" from tasks", f" from tasks where {where}", 1)
        # group-by templates: filter belongs before GROUP BY (handled above
        # since ' from tasks group' has no WHERE and takes the else branch)
    query_cmd = os.environ.get("BOARD_QUERY_CMD", "board-query")
    cmd = f'{query_cmd} --json --board {board} "{sql}"'
    return {"template": template, "board": board, "sql": sql,
            "command": cmd, "formatted": cmd,
            "note": "Run via your read-only board-query tool only; feed its JSON rows to "
                    "board_stats. Copy counts verbatim."}


def _run_board_query(board, sql):
    binary = os.environ.get("BOARD_QUERY_BIN")
    if not binary:
        raise StatsError("BOARD_QUERY_BIN not configured; run the template "
                         "command via your board-query tool and pass rows/counts in")
    r = subprocess.run([binary, "--json", "--board", board, sql],
                       capture_output=True, text=True, timeout=5)
    if r.returncode != 0:
        raise StatsError(f"board-query failed: {r.stderr.strip()[:200]}")
    return json.loads(r.stdout)


def board_stats(counts=None, rows=None, total=None, yesterday=None,
                template=None, board=None, project=None,
                digits=1, rounding="half_even"):
    """Verbatim stakeholder arithmetic. Stage counts must sum to total.

    counts: {stage: n}; rows: board-query JSON rows with a count column
    (n/count) and a label column (status/assignee/project/owner);
    yesterday: {stage: n} or {total: n, done: n} for deltas.
    """
    if template is not None and counts is None and rows is None:
        board = _board(board)
        t = board_template(template, board, project)
        rows = _run_board_query(board, t["sql"])
    if rows is not None:
        if not isinstance(rows, list) or not rows:
            raise StatsError("rows must be a non-empty list")
        counts = {}
        for row in rows:
            if not isinstance(row, dict):
                raise StatsError("rows must be objects")
            label = next((str(row[k]) for k in
                          ("status", "assignee", "project", "owner", "label")
                          if k in row), None)
            n = next((row[k] for k in ("n", "count") if k in row), None)
            if label is None or n is None:
                raise StatsError("each row needs a label and n/count")
            counts[label] = counts.get(label, 0) + int(num(n, "count"))
    if not isinstance(counts, dict) or not counts:
        raise StatsError("counts dict or rows required")
    counts = {str(k): int(num(v, f"counts[{k}]")) for k, v in counts.items()}
    if any(v < 0 for v in counts.values()):
        raise StatsError("counts must be non-negative")
    stage_sum = sum(counts.values())
    if total is not None:
        total = int(num(total, "total"))
        if stage_sum != total:
            raise StatsError(
                f"stage counts sum to {stage_sum}, not total {total}; "
                "escalate, do not adjust")
    else:
        total = stage_sum
    percents = {k: (v / total * 100 if total else 0.0)
                for k, v in counts.items()}
    out = {"counts": counts, "total": total, "stage_sum": stage_sum,
           "percents": percents, "sums_reconcile": True}
    lines = [f"{k}: {v} ({fmt(percents[k], digits, rounding)}%)"
             for k, v in counts.items()]
    lines.append(f"Total: {total}")
    if yesterday is not None:
        if not isinstance(yesterday, dict):
            raise StatsError("yesterday must be a counts dict")
        deltas = {}
        for k, v in counts.items():
            if k in yesterday:
                deltas[k] = v - int(num(yesterday[k], f"yesterday[{k}]"))
        y_total = yesterday.get("total", sum(
            int(num(v)) for k, v in yesterday.items() if k in counts))
        deltas["total"] = total - int(num(y_total, "yesterday total"))
        out["deltas_vs_yesterday"] = deltas
        lines.append("Change since yesterday: " + ", ".join(
            f"{k} {d:+d}" for k, d in deltas.items()))
    out["formatted"] = "\n".join(lines)
    return out
