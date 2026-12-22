"""v19: Zero-Dependency SQLite FTS5 Long-Term Episodic Memory & User-Taught Rules (memory/episodic.db)."""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)


class EpisodicMemoryStore:
    """Persistent SQLite FTS5 store for user-taught rules and long-term task episodes (<2ms recall)."""

    def __init__(self, db_path: str = "memory/episodic.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fts_enabled = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scope TEXT NOT NULL DEFAULT 'global',
                    rule_text TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'user',
                    priority INTEGER NOT NULL DEFAULT 10,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    app_key TEXT NOT NULL DEFAULT 'desktop',
                    goal TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    lesson TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts
                    USING fts5(kind, scope, content, ref_id UNINDEXED)
                    """
                )
                self._fts_enabled = True
            except Exception:
                self._fts_enabled = False
            conn.commit()

    def remember_rule(
        self,
        rule_text: str,
        scope: str = "global",
        source: str = "user",
        priority: int = 10,
    ) -> Tuple[int, bool]:
        """Persist a user-taught rule permanently (deduplicated). Returns (rule_id, is_new)."""
        clean = " ".join((rule_text or "").strip().split())
        sc = (scope or "global").strip().lower() or "global"
        if not clean:
            return 0, False
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT id FROM user_rules WHERE scope = ? AND lower(rule_text) = lower(?)",
                (sc, clean),
            ).fetchone()
            if row is not None:
                return int(row["id"]), False
            cur = conn.execute(
                "INSERT INTO user_rules(scope, rule_text, source, priority, created_at) VALUES (?, ?, ?, ?, ?)",
                (sc, clean, source, int(priority), time.time()),
            )
            rid = int(cur.lastrowid)
            if self._fts_enabled:
                conn.execute(
                    "INSERT INTO memory_fts(kind, scope, content, ref_id) VALUES ('rule', ?, ?, ?)",
                    (sc, clean, rid),
                )
            conn.commit()
            return rid, True

    def record_episode(self, app_key: str, goal: str, outcome: str, lesson: str) -> int:
        ak = (app_key or "desktop").strip().lower()
        g = (goal or "").strip()[:200]
        o = (outcome or "").strip()[:40]
        l = (lesson or "").strip()[:300]
        if not g or not l:
            return 0
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                "INSERT INTO episodes(app_key, goal, outcome, lesson, created_at) VALUES (?, ?, ?, ?, ?)",
                (ak, g, o, l, time.time()),
            )
            eid = int(cur.lastrowid)
            if self._fts_enabled:
                conn.execute(
                    "INSERT INTO memory_fts(kind, scope, content, ref_id) VALUES ('episode', ?, ?, ?)",
                    (ak, f"{g} -> {l}", eid),
                )
            conn.commit()
            return eid

    def list_rules(self, scope: str = "") -> List[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            if scope:
                sc = scope.strip().lower()
                rows = conn.execute(
                    "SELECT id, scope, rule_text, priority, hit_count FROM user_rules "
                    "WHERE scope IN ('global', ?) ORDER BY priority DESC, id DESC LIMIT 30",
                    (sc,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, scope, rule_text, priority, hit_count FROM user_rules "
                    "ORDER BY priority DESC, id DESC LIMIT 50"
                ).fetchall()
            return [dict(r) for r in rows]

    def recall(self, query: str = "", app_key: str = "", limit: int = 8) -> List[str]:
        """Fast <2ms recall of active global/app rules + FTS5-matched episodic lessons."""
        results: List[str] = []
        seen: set[str] = set()
        ak = (app_key or "").strip().lower()

        with self._lock, closing(self._connect()) as conn:
            # 1. Always include top global + active-app user rules first
            if ak:
                rule_rows = conn.execute(
                    "SELECT scope, rule_text FROM user_rules WHERE scope IN ('global', ?) "
                    "ORDER BY CASE WHEN scope = ? THEN 0 ELSE 1 END, priority DESC, id DESC LIMIT ?",
                    (ak, ak, max(2, limit)),
                ).fetchall()
            else:
                rule_rows = conn.execute(
                    "SELECT scope, rule_text FROM user_rules WHERE scope = 'global' "
                    "ORDER BY priority DESC, id DESC LIMIT ?",
                    (max(2, limit),),
                ).fetchall()

            for r in rule_rows:
                line = f"[{r['scope']}] {r['rule_text']}"
                if line not in seen:
                    seen.add(line)
                    results.append(line)

            # 2. FTS5 search across rules & episodes for the query
            toks = [t for t in re.findall(r"[^\W_]+", (query or "").lower()) if len(t) >= 2][:6]
            if toks and len(results) < limit:
                rem = limit - len(results)
                if self._fts_enabled:
                    fts_q = " OR ".join(f'"{t}"' for t in toks)
                    try:
                        fts_rows = conn.execute(
                            "SELECT kind, scope, content FROM memory_fts WHERE memory_fts MATCH ? "
                            "ORDER BY bm25(memory_fts) LIMIT ?",
                            (fts_q, rem * 2),
                        ).fetchall()
                        for r in fts_rows:
                            line = f"[{r['kind']}:{r['scope']}] {r['content']}"
                            if line not in seen:
                                seen.add(line)
                                results.append(line)
                                if len(results) >= limit:
                                    break
                    except Exception:
                        pass
                else:
                    like_pat = f"%{toks[0]}%"
                    ep_rows = conn.execute(
                        "SELECT app_key, goal, lesson FROM episodes WHERE lower(goal) LIKE ? OR lower(lesson) LIKE ? "
                        "ORDER BY id DESC LIMIT ?",
                        (like_pat, like_pat, rem),
                    ).fetchall()
                    for r in ep_rows:
                        line = f"[episode:{r['app_key']}] {r['goal']} -> {r['lesson']}"
                        if line not in seen:
                            seen.add(line)
                            results.append(line)

        return results[:limit]

    def format_for_context(self, query: str = "", app_key: str = "", limit: int = 6) -> str:
        items = self.recall(query=query, app_key=app_key, limit=limit)
        if not items:
            return ""
        return "REMEMBERED USER RULES & MEMORY:\n" + "\n".join(f"- {it}" for it in items)
