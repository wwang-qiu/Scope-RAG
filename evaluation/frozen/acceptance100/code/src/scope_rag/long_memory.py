"""本地SQLite长期用户问题记忆；显式开启、固定会话范围、可删除与到期清理。"""

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID

from scope_rag.context import ContextManager


class LongTermMemory:
    # 功能：建立本地记忆表；不保存模型答案、API密钥、政策证据或真实订单数据。
    def __init__(self, path: Path, ttl_days=30, max_sessions=128, max_turns=64, clock=time.time):
        self.path, self.clock = path, clock
        self.ttl = ttl_days * 86400
        self.max_sessions, self.max_turns = max_sessions, max_turns
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS sessions "
                "(sid TEXT PRIMARY KEY, scope TEXT NOT NULL, touched REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS turns "
                "(id INTEGER PRIMARY KEY, sid TEXT NOT NULL, question TEXT NOT NULL)"
            )

    # 功能：使用参数化SQL和短连接，避免将用户内容拼接成SQL语句。
    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    # 功能：验证会话ID及固定范围，拒绝把不同品类记忆混入当前问题。
    def identity(self, sid, scope):
        return str(UUID(sid)), json.dumps(list(scope), ensure_ascii=False)

    # 功能：清理过期和容量溢出的会话及其历史，避免无限保留输入。
    def prune(self, db):
        db.execute("DELETE FROM sessions WHERE touched < ?", (self.clock() - self.ttl,))
        db.execute(
            "DELETE FROM sessions WHERE sid IN (SELECT sid FROM sessions "
            "ORDER BY touched DESC LIMIT -1 OFFSET ?)",
            (self.max_sessions,),
        )
        db.execute("DELETE FROM turns WHERE sid NOT IN (SELECT sid FROM sessions)")

    # 功能：只持久化用户同意保存的完整问题，范围改变则删除旧历史。
    def remember(self, sid, scope, question):
        sid, scope_json = self.identity(sid, scope)
        if not question.strip() or len(question) > 2000:
            raise ValueError("记忆问题为空或超过长度限制")
        with self.connect() as db:
            old = db.execute("SELECT scope FROM sessions WHERE sid=?", (sid,)).fetchone()
            if old and old[0] != scope_json:
                db.execute("DELETE FROM turns WHERE sid=?", (sid,))
            db.execute(
                "INSERT OR REPLACE INTO sessions VALUES (?,?,?)", (sid, scope_json, self.clock())
            )
            db.execute("INSERT INTO turns(sid,question) VALUES (?,?)", (sid, question))
            db.execute(
                "DELETE FROM turns WHERE sid=? AND id NOT IN "
                "(SELECT id FROM turns WHERE sid=? ORDER BY id DESC LIMIT ?)",
                (sid, sid, self.max_turns),
            )
            self.prune(db)

    # 功能：重启后仍可按同一会话读取历史，用抽取式压缩返回相关原话和诊断。
    def recall(self, sid, scope, question, max_chars=6000):
        sid, scope_json = self.identity(sid, scope)
        with self.connect() as db:
            self.prune(db)
            old = db.execute("SELECT scope FROM sessions WHERE sid=?", (sid,)).fetchone()
            if not old or old[0] != scope_json:
                if old:
                    db.execute("DELETE FROM sessions WHERE sid=?", (sid,))
                    db.execute("DELETE FROM turns WHERE sid=?", (sid,))
                return [], {"enabled": True, "matched": False}
            history = [
                row[0]
                for row in db.execute("SELECT question FROM turns WHERE sid=? ORDER BY id", (sid,))
            ]
            db.execute("UPDATE sessions SET touched=? WHERE sid=?", (self.clock(), sid))
        turns, compression = ContextManager(max_chars).prepare(question, history)
        return turns, {"enabled": True, "matched": bool(turns), "compression": compression}

    # 功能：按会话立即删除持久记忆，清除按钮同时清除短期和长期数据。
    def forget(self, sid):
        sid = str(UUID(sid))
        with self.connect() as db:
            db.execute("DELETE FROM turns WHERE sid=?", (sid,))
            db.execute("DELETE FROM sessions WHERE sid=?", (sid,))
