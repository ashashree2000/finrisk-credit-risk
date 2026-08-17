"""Phase 1 steps 9-10: verify actual foreign-key relationships and
cardinality between tables — do NOT assume the architecture diagram in the
project spec is correct until this has run against real data (project
Rule 6).

Depends on the DuckDB tables materialized by inspect_schema.profile_all()
(they persist in data/interim/finrisk.duckdb), so run inspect_schema first.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Optional

from .config import FinRiskConfig, load_config
from .db_utils import get_duckdb_connection
from .logging_utils import get_logger

# (child_view, child_fk_col, parent_view_options, parent_key_col)
# parent_view_options is a list because SK_ID_CURR may legitimately belong
# to either application_train or application_test.
RELATIONSHIPS = [
    ("bureau", "SK_ID_CURR", ["application_train", "application_test"], "SK_ID_CURR"),
    ("bureau_balance", "SK_ID_BUREAU", ["bureau"], "SK_ID_BUREAU"),
    ("previous_application", "SK_ID_CURR", ["application_train", "application_test"], "SK_ID_CURR"),
    ("pos_cash_balance", "SK_ID_PREV", ["previous_application"], "SK_ID_PREV"),
    ("credit_card_balance", "SK_ID_PREV", ["previous_application"], "SK_ID_PREV"),
    ("installments_payments", "SK_ID_PREV", ["previous_application"], "SK_ID_PREV"),
]


@dataclass
class RelationshipCheck:
    child: str
    child_fk: str
    parents: list[str]
    parent_key: str
    status: str  # "checked" | "not_executed" | "error"
    child_row_count: Optional[int] = None
    orphan_row_count: Optional[int] = None
    orphan_rate: Optional[float] = None
    distinct_children_per_parent_avg: Optional[float] = None
    error: Optional[str] = None


def _view_exists(con, view_name: str) -> bool:
    row = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
        [view_name],
    ).fetchone()
    return row[0] > 0


def check_relationship(con, cfg: FinRiskConfig, child, child_fk, parents, parent_key) -> RelationshipCheck:
    logger = get_logger(__name__, cfg.logs_dir)

    if not _view_exists(con, child) or not any(_view_exists(con, p) for p in parents):
        return RelationshipCheck(
            child=child, child_fk=child_fk, parents=parents, parent_key=parent_key,
            status="not_executed",
        )

    try:
        available_parents = [p for p in parents if _view_exists(con, p)]
        union_sql = " UNION ".join(f'SELECT "{parent_key}" FROM {p}' for p in available_parents)

        child_row_count = con.execute(f"SELECT COUNT(*) FROM {child}").fetchone()[0]

        orphan_row_count = con.execute(
            f'SELECT COUNT(*) FROM {child} c '
            f'WHERE c."{child_fk}" IS NOT NULL AND c."{child_fk}" NOT IN ({union_sql})'
        ).fetchone()[0]

        avg_children_per_parent = con.execute(
            f'SELECT AVG(cnt) FROM (SELECT "{child_fk}", COUNT(*) AS cnt FROM {child} '
            f'GROUP BY "{child_fk}") t'
        ).fetchone()[0]

        result = RelationshipCheck(
            child=child, child_fk=child_fk, parents=available_parents, parent_key=parent_key,
            status="checked",
            child_row_count=child_row_count,
            orphan_row_count=orphan_row_count,
            orphan_rate=round(orphan_row_count / child_row_count, 6) if child_row_count else 0.0,
            distinct_children_per_parent_avg=round(float(avg_children_per_parent), 4)
            if avg_children_per_parent is not None else None,
        )
        logger.info(
            "Relationship %s.%s -> %s: orphan_rate=%s avg_children_per_parent=%s",
            child, child_fk, available_parents, result.orphan_rate,
            result.distinct_children_per_parent_avg,
        )
        return result
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed relationship check %s.%s -> %s: %s", child, child_fk, parents, exc)
        return RelationshipCheck(
            child=child, child_fk=child_fk, parents=parents, parent_key=parent_key,
            status="error", error=str(exc),
        )


def check_all_relationships(cfg: FinRiskConfig) -> list[RelationshipCheck]:
    con = get_duckdb_connection(cfg)
    results = [check_relationship(con, cfg, *r) for r in RELATIONSHIPS]
    con.close()
    return results


if __name__ == "__main__":
    cfg = load_config()
    results = check_all_relationships(cfg)
    out_path = cfg.data_interim / "relationship_checks.json"
    out_path.write_text(json.dumps([asdict(r) for r in results], indent=2, default=str))
    print(f"Wrote {out_path}")
    for r in results:
        print(f"  {r.child}.{r.child_fk} -> {r.parents}: {r.status}")
