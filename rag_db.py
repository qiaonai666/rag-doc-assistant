"""RAG 文档助手的 SQLite 语料与管理库（仅用 Python 标准库 sqlite3，零额外依赖）。

数据表：
- documents     RAG 主语料表（id, content, category, source, created_at, updated_at）
- query_logs    每次 /api/ask 的检索与拦截日志（不含任何 API Key）
- eval_runs     eval_auto.py 历次回归汇总
- eval_results  eval_auto.py 逐题明细
"""

from __future__ import annotations

import datetime
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SEED_FILE = BASE_DIR / "我的资料.txt"
DEFAULT_CATEGORY = "AI知识库"

_DB_LOCK = threading.Lock()
_INITIALIZED_PATHS: set[str] = set()

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id         INTEGER PRIMARY KEY,
    content    TEXT NOT NULL,
    category   TEXT,
    source     TEXT,
    created_at TEXT,
    updated_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_documents_category ON documents(category);

CREATE TABLE IF NOT EXISTS query_logs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL,
    doc_id          TEXT NOT NULL,
    question        TEXT NOT NULL,
    rewritten_query TEXT,
    top_score       REAL,
    threshold       REAL,
    search_mode     TEXT,
    rerank_used     INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL,
    latency_ms      REAL NOT NULL,
    top_chunk_ids   TEXT,
    error_msg       TEXT
);

CREATE INDEX IF NOT EXISTS idx_query_logs_created_at ON query_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_query_logs_status ON query_logs(status);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    base_url    TEXT NOT NULL,
    total       INTEGER NOT NULL,
    passed      INTEGER NOT NULL,
    top1        INTEGER NOT NULL,
    top3        INTEGER NOT NULL,
    guard_pass  INTEGER NOT NULL,
    guard_total INTEGER NOT NULL,
    avg_ms      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_results (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       INTEGER NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    case_id      TEXT NOT NULL,
    case_type    TEXT NOT NULL,
    question     TEXT NOT NULL,
    expected     TEXT NOT NULL,
    actual       TEXT NOT NULL,
    rank_num     INTEGER,
    vec_score    REAL,
    rerank_score REAL,
    latency_ms   REAL NOT NULL,
    passed       INTEGER NOT NULL,
    reason       TEXT
);

CREATE INDEX IF NOT EXISTS idx_eval_results_run_id ON eval_results(run_id);
"""

DOC_COLUMNS = ("id", "content", "category", "source", "created_at", "updated_at")


def get_default_db_path() -> Path:
    """优先读 RAG_DB_PATH，其次 RAG_DATA_DIR/rag.db，默认项目 ./data/rag.db。"""
    env_db = os.environ.get("RAG_DB_PATH", "").strip()
    if env_db:
        return Path(env_db).expanduser()
    env_data = os.environ.get("RAG_DATA_DIR", "").strip()
    if env_data:
        return Path(env_data).expanduser() / "rag.db"
    return BASE_DIR / "data" / "rag.db"


def _now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10)
    conn.execute("PRAGMA foreign_keys = ON;")
    # 使用 DELETE 回滚日志模式，保证 Windows 宿主机与 Docker 挂载卷之间互访安全
    conn.execute("PRAGMA journal_mode = DELETE;")
    return conn


def _row_to_dict(row: tuple[Any, ...] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return dict(zip(DOC_COLUMNS, row))


def ensure_db(db_path: Path | None = None) -> Path:
    """确保数据库文件与表结构就绪；如检测到旧版元数据表 documents，安全迁移为 doc_files。"""
    target = db_path or get_default_db_path()
    key = str(target.resolve())
    if key in _INITIALIZED_PATHS and target.exists():
        return target
    with _DB_LOCK:
        if key in _INITIALIZED_PATHS and target.exists():
            return target
        conn = _connect(target)
        try:
            # 兼容迁移早期版本（旧 documents 表使用 doc_id 列存文件元数据）
            has_docs = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents'"
            ).fetchone()
            if has_docs:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
                if "content" not in cols:
                    conn.execute("PRAGMA foreign_keys = OFF;")
                    conn.execute("DROP TABLE IF EXISTS chunks;")
                    conn.execute("DROP TABLE IF EXISTS doc_files;")
                    conn.execute("ALTER TABLE documents RENAME TO doc_files;")
                    conn.commit()
                    conn.execute("PRAGMA foreign_keys = ON;")

            conn.executescript(SCHEMA_SQL)
            conn.commit()
            _INITIALIZED_PATHS.add(key)
        finally:
            conn.close()
    return target


def read_seed_paragraphs(txt_path: Path = DEFAULT_SEED_FILE) -> list[str]:
    """按空行切分种子 txt 语料（保留原始段落顺序）。"""
    raw = txt_path.read_bytes().decode("utf-8", errors="replace")
    return [c.strip() for c in raw.replace("\r\n", "\n").split("\n\n") if c.strip()]


def seed_from_txt(
    db_path: Path | None = None,
    txt_path: Path = DEFAULT_SEED_FILE,
    category: str = DEFAULT_CATEGORY,
) -> tuple[int, int]:
    """幂等导入 txt 语料到 documents 表（保留段落原始序号作为 id）。

    返回 (本次新增行数, 导入后总行数)。重复执行不会产生重复行，也不会覆盖已有修改。
    """
    target = ensure_db(db_path)
    paragraphs = read_seed_paragraphs(txt_path)
    now = _now_str()
    source = txt_path.name
    with _DB_LOCK:
        conn = _connect(target)
        try:
            before_cnt = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            conn.executemany(
                """
                INSERT OR IGNORE INTO documents (id, content, category, source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [(idx, text, category, source, now, now) for idx, text in enumerate(paragraphs, 1)],
            )
            conn.commit()
            after_cnt = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            return after_cnt - before_cnt, after_cnt
        finally:
            conn.close()


def load_or_seed_corpus(
    db_path: Path | None = None,
    txt_path: Path = DEFAULT_SEED_FILE,
) -> list[tuple[int, str]]:
    """启动/检索读取主语料：若数据库不存在或 documents 为空，则自动建表并从 txt 种子导入；
    否则直接从 SQLite 按 id 升序读取。
    """
    target = ensure_db(db_path)
    with _DB_LOCK:
        conn = _connect(target)
        try:
            rows = conn.execute("SELECT id, content FROM documents ORDER BY id ASC").fetchall()
        finally:
            conn.close()

    if not rows and txt_path.exists():
        seed_from_txt(target, txt_path)
        with _DB_LOCK:
            conn = _connect(target)
            try:
                rows = conn.execute("SELECT id, content FROM documents ORDER BY id ASC").fetchall()
            finally:
                conn.close()
    return [(int(r[0]), str(r[1])) for r in rows]


# ---------- 参数化 CRUD 函数（update/delete 仅针对单条 id 并返回修改前后记录） ----------

def get_document(db_path: Path | None, doc_id: int) -> dict[str, Any] | None:
    target = ensure_db(db_path)
    with _DB_LOCK:
        conn = _connect(target)
        try:
            row = conn.execute(
                "SELECT id, content, category, source, created_at, updated_at FROM documents WHERE id = ?",
                (int(doc_id),),
            ).fetchone()
            return _row_to_dict(row)
        finally:
            conn.close()


def add_document(
    db_path: Path | None,
    content: str,
    category: str | None = DEFAULT_CATEGORY,
    source: str = "manual",
    doc_id: int | None = None,
) -> dict[str, Any]:
    text = content.strip()
    if not text:
        raise ValueError("content 不能为空。")
    target = ensure_db(db_path)
    now = _now_str()
    with _DB_LOCK:
        conn = _connect(target)
        try:
            if doc_id is not None:
                conn.execute(
                    """
                    INSERT INTO documents (id, content, category, source, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (int(doc_id), text, category, source, now, now),
                )
                new_id = int(doc_id)
            else:
                cur = conn.execute(
                    """
                    INSERT INTO documents (content, category, source, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (text, category, source, now, now),
                )
                new_id = int(cur.lastrowid)
            conn.commit()
            row = conn.execute(
                "SELECT id, content, category, source, created_at, updated_at FROM documents WHERE id = ?",
                (new_id,),
            ).fetchone()
            return _row_to_dict(row)  # type: ignore[return-value]
        finally:
            conn.close()


def update_document(
    db_path: Path | None,
    doc_id: int,
    *,
    content: str | None = None,
    category: str | None = None,
    source: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """按单个 id 更新记录，返回 (更新前, 更新后)。"""
    if content is None and category is None and source is None:
        raise ValueError("至少需要提供 content / category / source 中的一项。")
    if content is not None and not content.strip():
        raise ValueError("content 不能为空。")
    target = ensure_db(db_path)
    with _DB_LOCK:
        conn = _connect(target)
        try:
            before = _row_to_dict(
                conn.execute(
                    "SELECT id, content, category, source, created_at, updated_at FROM documents WHERE id = ?",
                    (int(doc_id),),
                ).fetchone()
            )
            if before is None:
                raise LookupError(f"未找到 id={doc_id} 的记录。")
            new_content = content.strip() if content is not None else before["content"]
            new_category = category if category is not None else before["category"]
            new_source = source if source is not None else before["source"]
            now = _now_str()
            conn.execute(
                """
                UPDATE documents
                SET content = ?, category = ?, source = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_content, new_category, new_source, now, int(doc_id)),
            )
            conn.commit()
            after = _row_to_dict(
                conn.execute(
                    "SELECT id, content, category, source, created_at, updated_at FROM documents WHERE id = ?",
                    (int(doc_id),),
                ).fetchone()
            )
            return before, after  # type: ignore[return-value]
        finally:
            conn.close()


def delete_document(db_path: Path | None, doc_id: int) -> dict[str, Any]:
    """按单个 id 删除记录，返回删除前的记录。"""
    target = ensure_db(db_path)
    with _DB_LOCK:
        conn = _connect(target)
        try:
            before = _row_to_dict(
                conn.execute(
                    "SELECT id, content, category, source, created_at, updated_at FROM documents WHERE id = ?",
                    (int(doc_id),),
                ).fetchone()
            )
            if before is None:
                raise LookupError(f"未找到 id={doc_id} 的记录。")
            conn.execute("DELETE FROM documents WHERE id = ?", (int(doc_id),))
            conn.commit()
            return before
        finally:
            conn.close()


def list_by_category(db_path: Path | None, category: str) -> list[dict[str, Any]]:
    target = ensure_db(db_path)
    with _DB_LOCK:
        conn = _connect(target)
        try:
            rows = conn.execute(
                """
                SELECT id, content, category, source, created_at, updated_at
                FROM documents
                WHERE category = ?
                ORDER BY id ASC
                """,
                (category,),
            ).fetchall()
            return [_row_to_dict(r) for r in rows]  # type: ignore[misc]
        finally:
            conn.close()


def search_by_keyword(db_path: Path | None, keyword: str) -> list[dict[str, Any]]:
    target = ensure_db(db_path)
    escaped = keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    pattern = f"%{escaped}%"
    with _DB_LOCK:
        conn = _connect(target)
        try:
            rows = conn.execute(
                """
                SELECT id, content, category, source, created_at, updated_at
                FROM documents
                WHERE content LIKE ? ESCAPE '\\'
                ORDER BY id ASC
                """,
                (pattern,),
            ).fetchall()
            return [_row_to_dict(r) for r in rows]  # type: ignore[misc]
        finally:
            conn.close()


def count_documents(db_path: Path | None = None) -> int:
    target = ensure_db(db_path)
    with _DB_LOCK:
        conn = _connect(target)
        try:
            return int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        finally:
            conn.close()


# ---------- 查询日志与评测记录（绝不写入 API Key） ----------

def log_query(
    db_path: Path,
    *,
    doc_id: str,
    question: str,
    status: str,
    latency_ms: float,
    rewritten_query: str | None = None,
    top_score: float | None = None,
    threshold: float | None = None,
    search_mode: str | None = None,
    rerank_used: bool = False,
    sources: list[dict[str, Any]] | None = None,
    error_msg: str | None = None,
) -> None:
    try:
        ensure_db(db_path)
        chunk_ids = ""
        if sources:
            chunk_ids = ",".join(f"#{s.get('index')}" for s in sources[:5] if s.get("index") is not None)
        with _DB_LOCK:
            conn = _connect(db_path)
            try:
                conn.execute(
                    """
                    INSERT INTO query_logs (
                        created_at, doc_id, question, rewritten_query, top_score,
                        threshold, search_mode, rerank_used, status, latency_ms,
                        top_chunk_ids, error_msg
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        _now_str(),
                        doc_id,
                        question[:600],
                        rewritten_query,
                        round(float(top_score), 4) if top_score is not None else None,
                        round(float(threshold), 4) if threshold is not None else None,
                        search_mode,
                        1 if rerank_used else 0,
                        status,
                        round(float(latency_ms), 1),
                        chunk_ids or None,
                        (error_msg or "")[:300] or None,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
    except Exception as e:
        print(f"[RAG-DB] 写入查询日志失败（不影响搜索）：{type(e).__name__}: {e}")


def record_eval_run(
    db_path: Path,
    base_url: str,
    summary: dict[str, Any],
    results: list[dict[str, Any]],
) -> int | None:
    try:
        ensure_db(db_path)

        def _to_float(val: Any) -> float | None:
            if val is None or val == "-":
                return None
            try:
                return float(val)
            except Exception:
                return None

        with _DB_LOCK:
            conn = _connect(db_path)
            try:
                cur = conn.execute(
                    """
                    INSERT INTO eval_runs (
                        created_at, base_url, total, passed, top1, top3,
                        guard_pass, guard_total, avg_ms
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        _now_str(),
                        base_url,
                        int(summary["total"]),
                        int(summary["passed"]),
                        int(summary["top1"]),
                        int(summary["top3"]),
                        int(summary["guard_pass"]),
                        int(summary["guard_total"]),
                        round(float(summary["avg_ms"]), 1),
                    ),
                )
                run_id = int(cur.lastrowid)
                conn.executemany(
                    """
                    INSERT INTO eval_results (
                        run_id, case_id, case_type, question, expected, actual,
                        rank_num, vec_score, rerank_score, latency_ms, passed, reason
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            run_id,
                            r["id"],
                            r["type"],
                            r["question"],
                            r["expected"],
                            r["actual"],
                            r.get("rank_num"),
                            _to_float(r.get("vec")),
                            _to_float(r.get("rerank")),
                            float(r["ms"]),
                            1 if r["passed"] else 0,
                            r.get("reason") or None,
                        )
                        for r in results
                    ],
                )
                conn.commit()
                return run_id
            finally:
                conn.close()
    except Exception as e:
        print(f"[RAG-DB] 写入评测记录失败：{type(e).__name__}: {e}")
        return None
