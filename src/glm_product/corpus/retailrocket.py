"""Retailrocket archive corpus adapter for symbolic discovery."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVE_FILES = (
    "events.csv",
    "category_tree.csv",
    "item_properties_part1.csv",
    "item_properties_part2.csv",
)

PROCESSED_DIRNAME = "processed"
NORMALIZED_EVENTS = "events.parquet"
ITEM_CATEGORIES = "item_categories.parquet"


def is_archive_corpus(corpus_path: Path) -> bool:
    corpus_path = Path(corpus_path)
    return (corpus_path / "events.csv").exists()


def is_full_retailrocket_archive(corpus_path: Path) -> bool:
    """True when the corpus includes Retailrocket item property files."""
    corpus_path = Path(corpus_path)
    return (
        (corpus_path / "events.csv").exists()
        and (corpus_path / "item_properties_part1.csv").exists()
        and (corpus_path / "item_properties_part2.csv").exists()
    )


def default_archive_path() -> Path:
    from glm_product.runtime.paths import retailrocket_corpus_path

    pointed = retailrocket_corpus_path()
    if pointed is not None:
        return pointed
    raise FileNotFoundError(
        "Retailrocket corpus not configured. Set data/retailrocket.path, GLM_DATA_PATH, "
        "or symlink data/retailrocket to your corpus directory."
    )


def _root_category_map(tree: pd.DataFrame) -> dict[int, int]:
    parent = {
        int(row.categoryid): int(row.parentid)
        for row in tree.itertuples(index=False)
        if pd.notna(row.parentid)
    }
    roots: dict[int, int] = {}

    def root_for(category_id: int) -> int:
        if category_id in roots:
            return roots[category_id]
        seen = {category_id}
        current = category_id
        while current in parent:
            current = parent[current]
            if current in seen:
                break
            seen.add(current)
        roots[category_id] = current
        return current

    for category_id in tree["categoryid"].astype(int):
        root_for(int(category_id))
    return roots


def build_item_category_lookup(archive_path: Path, *, item_ids: set[int] | None = None) -> pd.Series:
    """Return latest root category id per item from property files."""
    archive_path = Path(archive_path)
    processed_dir = archive_path / PROCESSED_DIRNAME
    cache_path = processed_dir / ITEM_CATEGORIES
    if cache_path.exists() and item_ids is None:
        cached = pd.read_parquet(cache_path)
        return cached.set_index("itemid")["root_categoryid"]

    import duckdb

    part1 = archive_path / "item_properties_part1.csv"
    part2 = archive_path / "item_properties_part2.csv"
    con = duckdb.connect()
    query = f"""
        SELECT itemid, CAST(value AS INTEGER) AS categoryid
        FROM (
            SELECT timestamp, itemid, value
            FROM read_csv('{part1}', header=true, auto_detect=true)
            WHERE property = 'categoryid'
            UNION ALL
            SELECT timestamp, itemid, value
            FROM read_csv('{part2}', header=true, auto_detect=true)
            WHERE property = 'categoryid'
        ) props
        QUALIFY ROW_NUMBER() OVER (PARTITION BY itemid ORDER BY timestamp DESC) = 1
    """
    frame = con.sql(query).df()
    if item_ids is not None:
        frame = frame[frame["itemid"].isin(item_ids)]

    if frame.empty:
        return pd.Series(dtype="Int64")

    tree = pd.read_csv(archive_path / "category_tree.csv")
    roots = _root_category_map(tree)
    frame["root_categoryid"] = frame["categoryid"].map(lambda cid: roots.get(int(cid), int(cid)))

    if item_ids is None:
        processed_dir.mkdir(parents=True, exist_ok=True)
        frame[["itemid", "categoryid", "root_categoryid"]].to_parquet(cache_path, index=False)

    return frame.set_index("itemid")["root_categoryid"]


def _load_events_csv(archive_path: Path, *, max_rows: int | None = None) -> pd.DataFrame:
    archive_path = Path(archive_path)
    return pd.read_csv(archive_path / "events.csv", nrows=max_rows)


def _assign_sessions(events: pd.DataFrame, gap_minutes: int = 30) -> pd.DataFrame:
    events = events.sort_values(["visitorid", "timestamp"]).copy()
    gap_ms = gap_minutes * 60 * 1000
    prev_ts = events.groupby("visitorid")["timestamp"].shift(1)
    new_session = (events["timestamp"] - prev_ts > gap_ms) | prev_ts.isna()
    events["session_id"] = new_session.groupby(events["visitorid"]).cumsum().astype(int)
    events["session_key"] = (
        events["visitorid"].astype(str) + ":" + events["session_id"].astype(str)
    )
    return events


def enrich_event_features(events: pd.DataFrame) -> pd.DataFrame:
    """Add session, handoff, and timing features to a normalized event frame."""
    events = events.sort_values(["visitorid", "timestamp"]).copy()
    events["event_dt"] = pd.to_datetime(events["timestamp"], unit="ms")
    events["week_start"] = events["event_dt"].dt.to_period("W-MON").dt.start_time.dt.strftime("%Y-%m-%d")
    events["hour"] = events["event_dt"].dt.hour
    events["weekday"] = events["event_dt"].dt.weekday
    events["category_id"] = events["category_id"].astype(str)
    events = _assign_sessions(events)
    events["person_id"] = events["visitorid"].astype(str)
    events["counterparty_id"] = events["itemid"].astype(str)
    events["thread_id"] = events["session_key"]
    events["department"] = events["category_id"]

    prev_category = events.groupby("visitorid")["category_id"].shift(1)
    events["handoff"] = ((events["department"] != prev_category) & prev_category.notna()).astype(int)
    events["cross_department"] = events["handoff"]
    events["after_hours"] = ((events["hour"] < 9) | (events["hour"] >= 18)).astype(int)
    events["weekend"] = (events["weekday"] >= 5).astype(int)
    events["manager_touch"] = (events["event"] == "addtocart").astype(int)
    events["escalation"] = (events["event"] == "addtocart").astype(int)
    events["decision_closed"] = (events["event"] == "transaction").astype(int)
    events["owner_clear"] = (events["event"].isin(["addtocart", "transaction"])).astype(int)
    events["unanswered"] = (events["event"] == "view").astype(int)
    events["negative_sentiment"] = 0

    prev_ts = events.groupby("visitorid")["timestamp"].shift(1)
    events["response_time_hours"] = ((events["timestamp"] - prev_ts) / 3_600_000).clip(lower=0).fillna(0)
    events["rapid_switch"] = ((events["handoff"] == 1) & (events["response_time_hours"] < 1.0)).astype(int)
    events["conflict_exposure"] = events["rapid_switch"]

    item_counts = events.groupby(["visitorid", "session_key", "itemid"]).cumcount() + 1
    events["thread_depth"] = item_counts.astype(float)
    return events


def normalize_archive_events(
    archive_path: Path,
    *,
    max_rows: int | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Convert Retailrocket events into the normalized event schema used by aggregation."""
    archive_path = Path(archive_path)
    processed_dir = archive_path / PROCESSED_DIRNAME
    cache_path = processed_dir / NORMALIZED_EVENTS

    if use_cache and cache_path.exists() and max_rows is None:
        cached = pd.read_parquet(cache_path)
        required = {"category_id", "person_id", "week_start", "handoff", "escalation"}
        if required.issubset(cached.columns):
            return cached

    raw = _load_events_csv(archive_path, max_rows=max_rows)

    item_ids = set(raw["itemid"].astype(int).unique())
    categories = build_item_category_lookup(archive_path)
    if item_ids:
        categories = categories[categories.index.isin(item_ids)]
    raw["category_id"] = raw["itemid"].map(categories).fillna(-1).astype(int).astype(str)

    raw = enrich_event_features(raw)

    if use_cache and max_rows is None:
        processed_dir.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(cache_path, index=False)

    return raw


def aggregate_visitor_week(events: pd.DataFrame) -> pd.DataFrame:
    """Aggregate normalized retail events to visitor-week feature rows."""
    if "category_id" not in events.columns and "department" in events.columns:
        events = events.assign(category_id=events["department"])

    group_cols = ["person_id", "week_start"]

    base = events.groupby(group_cols, sort=False).agg(
        evidence_count=("timestamp", "size"),
        cross_department_messages=("cross_department", "sum"),
        handoff_count=("handoff", "sum"),
        unique_counterparties=("itemid", "nunique"),
        manager_touch_count=("manager_touch", "sum"),
        after_hours_messages=("after_hours", "sum"),
        weekend_messages=("weekend", "sum"),
        response_time_hours=("response_time_hours", "mean"),
        thread_depth=("thread_depth", "mean"),
        unanswered_thread_count=("unanswered", "sum"),
        escalation_count=("escalation", "sum"),
        negative_sentiment_count=("negative_sentiment", "sum"),
        decision_closed=("decision_closed", "sum"),
        conflict_exposure=("conflict_exposure", "sum"),
        category_breadth=("category_id", "nunique"),
        department=("category_id", lambda s: s.mode().iloc[0] if len(s) else "-1"),
    ).reset_index()

    base["communication_volume"] = base["evidence_count"]
    base["decision_closure_rate"] = base["decision_closed"] / base["escalation_count"].clip(lower=1)
    # Closure = resolved demand (transactions / add-to-carts). Higher closure reduces session friction.
    base["bridge_score"] = (
        base["category_breadth"] / base["communication_volume"].clip(lower=1)
    ).clip(0.0, 1.0)

    cat_counts = (
        events.groupby([*group_cols, "category_id"], sort=False)
        .size()
        .reset_index(name="category_events")
    )
    cat_totals = cat_counts.groupby(group_cols, sort=False)["category_events"].sum().reset_index(name="total_events")
    cat_max = cat_counts.groupby(group_cols, sort=False)["category_events"].max().reset_index(name="top_category_events")
    cat_stats = cat_totals.merge(cat_max, on=group_cols)
    cat_stats["owner_clarity_score"] = cat_stats["top_category_events"] / cat_stats["total_events"].clip(lower=1)
    cat_stats["bottleneck_score"] = cat_stats["owner_clarity_score"].pow(2)
    cat_stats["department_centrality"] = cat_stats["owner_clarity_score"]

    item_counts = (
        events.groupby([*group_cols, "itemid"], sort=False)
        .size()
        .reset_index(name="item_events")
    )
    item_totals = item_counts.groupby(group_cols, sort=False)["item_events"].sum().reset_index(name="total_events")
    item_max = item_counts.groupby(group_cols, sort=False)["item_events"].max().reset_index(name="top_item_events")
    item_stats = item_totals.merge(item_max, on=group_cols)
    item_stats["workload_concentration"] = item_stats["top_item_events"] / item_stats["total_events"].clip(lower=1)

    repeat_items = (
        item_counts[item_counts["item_events"] > 1]
        .groupby(group_cols, sort=False)
        .size()
        .reset_index(name="repeat_items")
    )
    unique_items = item_counts.groupby(group_cols, sort=False).size().reset_index(name="unique_items")
    repeat_stats = unique_items.merge(repeat_items, on=group_cols, how="left").fillna(0)
    repeat_stats["reciprocity_score"] = repeat_stats["repeat_items"] / repeat_stats["unique_items"].clip(lower=1)

    base = base.merge(
        cat_stats[group_cols + ["owner_clarity_score", "bottleneck_score", "department_centrality"]],
        on=group_cols,
        how="left",
    )
    base = base.merge(
        item_stats[group_cols + ["workload_concentration"]],
        on=group_cols,
        how="left",
    )
    base = base.merge(repeat_stats[group_cols + ["reciprocity_score"]], on=group_cols, how="left")

    base = base.rename(columns={"person_id": "entity_id", "week_start": "period_start"})
    return base.drop(columns=["decision_closed", "category_breadth"])


def aggregate_category_week(events: pd.DataFrame) -> pd.DataFrame:
    visitor_week = aggregate_visitor_week(events)
    grouped = visitor_week.groupby(["department", "period_start"], as_index=False)
    numeric_cols = [
        "communication_volume",
        "cross_department_messages",
        "handoff_count",
        "unique_counterparties",
        "manager_touch_count",
        "after_hours_messages",
        "weekend_messages",
        "response_time_hours",
        "thread_depth",
        "unanswered_thread_count",
        "escalation_count",
        "negative_sentiment_count",
        "decision_closure_rate",
        "owner_clarity_score",
        "bridge_score",
        "bottleneck_score",
        "department_centrality",
        "workload_concentration",
        "reciprocity_score",
        "conflict_exposure",
    ]
    agg = grouped.agg(
        {
            "entity_id": "count",
            **{col: "mean" for col in numeric_cols},
            "evidence_count": "sum",
        }
    )
    agg = agg.rename(columns={"entity_id": "people_count"})
    agg["entity_id"] = agg["department"]
    return agg


def aggregate_session(events: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    grouped = events.groupby(["thread_id", "week_start", "department"], as_index=False)
    for (thread_id, week_start, department), group in grouped:
        evidence_count = len(group)
        category_counts = group["department"].value_counts(normalize=True)
        item_counts = group["itemid"].value_counts(normalize=True)
        unique_items = group["itemid"].nunique()
        repeat_items = (group.groupby("itemid").size() > 1).sum()
        rows.append(
            {
                "entity_id": thread_id,
                "period_start": week_start,
                "department": department,
                "evidence_count": evidence_count,
                "communication_volume": evidence_count,
                "cross_department_messages": int(group["cross_department"].sum()),
                "handoff_count": int(group["handoff"].sum()),
                "unique_counterparties": unique_items,
                "manager_touch_count": int(group["manager_touch"].sum()),
                "after_hours_messages": int(group["after_hours"].sum()),
                "weekend_messages": int(group["weekend"].sum()),
                "response_time_hours": float(group["response_time_hours"].mean()),
                "thread_depth": float(group["thread_depth"].mean()),
                "unanswered_thread_count": int(group["unanswered"].sum()),
                "escalation_count": int(group["escalation"].sum()),
                "negative_sentiment_count": int(group["negative_sentiment"].sum()),
                "decision_closure_rate": float(
                    group["decision_closed"].sum() / max(group["escalation"].sum(), 1)
                ),
                "owner_clarity_score": float(category_counts.max() if not category_counts.empty else 0.0),
                "bridge_score": float(min(1.0, group["department"].nunique() / max(evidence_count, 1))),
                "bottleneck_score": float(category_counts.pow(2).sum() if not category_counts.empty else 0.0),
                "department_centrality": float(category_counts.max() if not category_counts.empty else 0.0),
                "workload_concentration": float(item_counts.max() if not item_counts.empty else 0.0),
                "reciprocity_score": float(repeat_items / max(unique_items, 1)),
                "conflict_exposure": int(group["conflict_exposure"].sum()),
            }
        )
    return pd.DataFrame(rows)


def ensure_archive_processed(archive_path: Path, *, max_rows: int | None = None) -> Path:
    normalize_archive_events(archive_path, max_rows=max_rows, use_cache=max_rows is None)
    return Path(archive_path)
