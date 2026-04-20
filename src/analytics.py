"""
Event Logger + Analytics
=========================
Structured logging and offline analysis of shadow mode disagreement events.
Stores events to SQLite for fast querying, exports to JSON/CSV for analysis.
"""

import json
import sqlite3
import time
import logging
from pathlib import Path
from typing import Optional
from collections import defaultdict

import numpy as np
import pandas as pd

from engine import DisagreementEvent, DisagreementSeverity

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# SQLite Event Store
# ─────────────────────────────────────────────────────────────────────────────

class EventStore:
    """
    Persists disagreement events to SQLite for offline analysis.
    Schema designed for fast queries on severity, class, time window.
    """
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS events (
        event_id        TEXT PRIMARY KEY,
        timestamp       REAL NOT NULL,
        severity        TEXT NOT NULL,
        class_match     INTEGER NOT NULL,
        deployed_class  TEXT NOT NULL,
        challenger_class TEXT NOT NULL,
        deployed_conf   REAL NOT NULL,
        challenger_conf REAL NOT NULL,
        conf_delta      REAL NOT NULL,
        kl_divergence   REAL NOT NULL,
        js_divergence   REAL NOT NULL,
        input_hash      TEXT NOT NULL,
        sample_id       TEXT,
        scene_context   TEXT,
        deployed_logits TEXT,
        challenger_logits TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_severity  ON events(severity);
    CREATE INDEX IF NOT EXISTS idx_timestamp ON events(timestamp);
    CREATE INDEX IF NOT EXISTS idx_class     ON events(deployed_class, challenger_class);
    """

    def __init__(self, db_path: str = "data/shadow_events.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.executescript(self.SCHEMA)
        self._conn.commit()
        logger.info(f"EventStore initialized at {db_path}")

    def insert(self, event: DisagreementEvent):
        self._conn.execute("""
            INSERT OR IGNORE INTO events VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """, (
            event.event_id,
            event.timestamp,
            event.severity.value,
            int(event.class_match),
            event.deployed.class_name,
            event.challenger.class_name,
            event.deployed.confidence,
            event.challenger.confidence,
            event.confidence_delta,
            event.kl_divergence,
            event.js_divergence,
            event.input_hash,
            event.sample_id,
            json.dumps(event.scene_context) if event.scene_context else None,
            json.dumps(event.deployed.logits.tolist()),
            json.dumps(event.challenger.logits.tolist()),
        ))
        self._conn.commit()

    def to_dataframe(
        self,
        severity: Optional[str] = None,
        since: Optional[float] = None,
        limit: int = 10000,
    ) -> pd.DataFrame:
        query = "SELECT * FROM events WHERE 1=1"
        params = []
        if severity:
            query += " AND severity = ?"
            params.append(severity)
        if since:
            query += " AND timestamp >= ?"
            params.append(since)
        query += f" ORDER BY timestamp DESC LIMIT {limit}"
        return pd.read_sql_query(query, self._conn, params=params)

    def count_by_severity(self) -> dict:
        cursor = self._conn.execute(
            "SELECT severity, COUNT(*) FROM events GROUP BY severity"
        )
        return dict(cursor.fetchall())

    def export_jsonl(self, output_path: str, severity: Optional[str] = None):
        df = self.to_dataframe(severity=severity)
        with open(output_path, "w") as f:
            for _, row in df.iterrows():
                f.write(json.dumps(row.to_dict()) + "\n")
        logger.info(f"Exported {len(df)} events → {output_path}")

    def close(self):
        self._conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Analytics Engine
# ─────────────────────────────────────────────────────────────────────────────

class ShadowAnalytics:
    """
    Offline analytics on stored disagreement events.
    Generates reports for model comparison decisions.
    """

    def __init__(self, store: EventStore):
        self.store = store

    def confusion_between_models(self) -> pd.DataFrame:
        """Which class pairs cause the most disagreements?"""
        df = self.store.to_dataframe()
        disagreements = df[df["class_match"] == 0]
        return (
            disagreements
            .groupby(["deployed_class", "challenger_class"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )

    def severity_over_time(self, bin_minutes: int = 10) -> pd.DataFrame:
        """Tracks how disagreement rates evolve over the evaluation window."""
        df = self.store.to_dataframe()
        df["time_bin"] = pd.to_datetime(df["timestamp"], unit="s").dt.floor(
            f"{bin_minutes}min"
        )
        return (
            df.groupby(["time_bin", "severity"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )

    def critical_event_hotspots(self, top_n: int = 10) -> pd.DataFrame:
        """Most frequent class transitions in critical disagreements."""
        df = self.store.to_dataframe(severity="critical")
        if df.empty:
            return pd.DataFrame()
        return (
            df.groupby(["deployed_class", "challenger_class"])
            ["js_divergence"].agg(["count", "mean"])
            .sort_values("count", ascending=False)
            .head(top_n)
        )

    def latency_comparison(self) -> dict:
        """Compare deployed vs challenger latency distributions."""
        df = self.store.to_dataframe()
        # Note: latency is not stored in DB but tracked in engine stats
        return {
            "note": "Latency tracked in ShadowEngine.stats, not in event store",
            "total_events": len(df),
        }

    def promotion_report(
        self,
        min_samples: int = 1000,
        max_critical_rate: float = 0.005,
    ) -> dict:
        """Generate a model promotion recommendation report."""
        counts = self.store.count_by_severity()
        total = sum(counts.values())
        critical = counts.get("critical", 0)
        moderate = counts.get("moderate", 0)

        critical_rate = critical / total if total > 0 else 0
        disagreement_rate = (critical + moderate) / total if total > 0 else 0

        recommend = (
            total >= min_samples and
            critical_rate <= max_critical_rate
        )

        return {
            "total_evaluated": total,
            "severity_breakdown": counts,
            "critical_rate": round(critical_rate, 4),
            "disagreement_rate": round(disagreement_rate, 4),
            "min_samples_met": total >= min_samples,
            "critical_rate_ok": critical_rate <= max_critical_rate,
            "recommendation": "PROMOTE" if recommend else "DO NOT PROMOTE",
            "reason": (
                "All thresholds met." if recommend else
                f"Critical rate {critical_rate:.2%} exceeds threshold {max_critical_rate:.2%}"
                if critical_rate > max_critical_rate else
                f"Insufficient samples: {total} < {min_samples}"
            ),
        }

    def print_report(self):
        report = self.promotion_report()
        print("\n" + "=" * 60)
        print("SHADOW MODE PROMOTION REPORT")
        print("=" * 60)
        for k, v in report.items():
            print(f"  {k:25s}: {v}")
        print("=" * 60)

        confusion = self.confusion_between_models()
        if not confusion.empty:
            print("\nTop class disagreement pairs:")
            print(confusion.head(5).to_string(index=False))
