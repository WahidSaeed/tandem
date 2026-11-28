"""Per-utterance latency and quality metrics in ClickHouse, embedded via chDB.

chDB runs the ClickHouse engine in-process with a local data directory: no server, and it
keeps working offline. Every translated chunk becomes one row; /api/metrics aggregates them
(p50/p95 lag per model, stage timings, <WAIT> rate) for the live dashboard.

Conversation text is NOT stored unless METRICS_LOG_TEXT=1.
"""
import json
import os
import threading
import time
from pathlib import Path

from chdb import session as chs

DATA = Path(os.environ.get("METRICS_DIR", Path(__file__).resolve().parents[2] / "data" / "chdb"))
LOG_TEXT = os.environ.get("METRICS_LOG_TEXT", "0") == "1"

SCHEMA = """
CREATE TABLE IF NOT EXISTS tandem.chunks (
    ts          DateTime64(3),
    session     String,
    src         LowCardinality(String),
    tgt         LowCardinality(String),
    final       UInt8,
    waited      UInt8,
    asr_ms      UInt32,
    mt_ms       UInt32,
    lag_ms      UInt32,
    mt_model    LowCardinality(String),
    tts_backend LowCardinality(String),
    source_text String,
    translation String
) ENGINE = MergeTree ORDER BY ts
"""


def _q(s: str) -> str:
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


class Metrics:
    def __init__(self, mt_model: str, tts_backend: str):
        DATA.mkdir(parents=True, exist_ok=True)
        self.s = chs.Session(str(DATA))
        self.lock = threading.Lock()
        self.mt_model, self.tts_backend = mt_model, tts_backend
        with self.lock:
            self.s.query("CREATE DATABASE IF NOT EXISTS tandem")
            self.s.query(SCHEMA)

    def record(self, session: str, src: str, tgt: str, *, final: bool, waited: bool,
               asr_ms: int, mt_ms: int, lag_ms: int, source_text: str = "", translation: str = ""):
        if not LOG_TEXT:
            source_text = translation = ""
        row = ", ".join([
            f"fromUnixTimestamp64Milli({int(time.time() * 1000)})", _q(session), _q(src), _q(tgt),
            str(int(final)), str(int(waited)), str(int(asr_ms)), str(int(mt_ms)), str(int(lag_ms)),
            _q(self.mt_model), _q(self.tts_backend), _q(source_text), _q(translation)])
        with self.lock:
            self.s.query(f"INSERT INTO tandem.chunks VALUES ({row})")

    def _json(self, sql: str) -> list[dict]:
        with self.lock:
            out = self.s.query(sql, "JSON")
        return json.loads(out.bytes() or b'{"data":[]}')["data"]

    def summary(self) -> dict:
        return {
            "by_model": self._json("""
                SELECT mt_model, tts_backend,
                       countIf(waited = 0)                         AS spoken,
                       round(countIf(waited = 1) / count() * 100, 1) AS wait_pct,
                       round(quantileIf(0.5)(lag_ms, waited = 0))  AS lag_p50,
                       round(quantileIf(0.95)(lag_ms, waited = 0)) AS lag_p95,
                       round(avg(asr_ms))                          AS asr_avg,
                       round(avg(mt_ms))                           AS mt_avg
                FROM tandem.chunks GROUP BY mt_model, tts_backend ORDER BY spoken DESC"""),
            "by_direction": self._json("""
                SELECT src || '→' || tgt AS direction, count() AS chunks,
                       round(quantileIf(0.5)(lag_ms, waited = 0)) AS lag_p50
                FROM tandem.chunks GROUP BY direction ORDER BY direction"""),
            "recent": self._json("""
                SELECT formatDateTime(ts, '%H:%i:%S') AS time, src || '→' || tgt AS direction,
                       waited, asr_ms, mt_ms, lag_ms, mt_model
                FROM tandem.chunks ORDER BY ts DESC LIMIT 20"""),
        }
