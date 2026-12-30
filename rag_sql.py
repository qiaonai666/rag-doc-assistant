"""RAG 文档助手 SQLite 管理终端（用 SQL 直接查看、排查与管理你的知识库/日志/评测）。

用法：
  python rag_sql.py                         # 进入交互管理终端（自动定位 data/rag.db 或 rag.db）
  python rag_sql.py "SELECT * FROM documents;"
  python rag_sql.py --stats                 # 一眼看当前统计总览
"""

from __future__ import annotations

import argparse
import sqlite3
import time
import unicodedata
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def detect_default_db() -> Path:
    docker_db = BASE_DIR / "data" / "rag.db"
    local_db = BASE_DIR / "rag.db"
    if docker_db.exists():
        return docker_db
    if local_db.exists():
        return local_db
    return docker_db


def display_width(text: str) -> int:
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1
    return width


def pad_cell(text: str, target_width: int) -> str:
    return text + " " * max(0, target_width - display_width(text))


def format_val(val: object, max_width: int = 56) -> str:
    if val is None:
        return "NULL"
    s = str(val).replace("\r", " ").replace("\n", " ")
    if display_width(s) > max_width:
        out = []
        w = 0
        for ch in s:
            cw = 2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1
            if w + cw > max_width - 1:
                break
            out.append(ch)
            w += cw
        return "".join(out) + "…"
    return s


def print_table(headers: list[str], rows: list[tuple[object, ...]]) -> None:
    str_rows = [[format_val(v) for v in row] for row in rows]
    widths = [display_width(h) for h in headers]
    for r in str_rows:
        for i, cell in enumerate(r):
            w = display_width(cell)
            if w > widths[i]:
                widths[i] = w

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    print(sep)
    print("| " + " | ".join(pad_cell(h, widths[i]) for i, h in enumerate(headers)) + " |")
    print(sep)
    for r in str_rows:
        print("| " + " | ".join(pad_cell(cell, widths[i]) for i, cell in enumerate(r)) + " |")
    print(sep)


def print_stats(conn: sqlite3.Connection) -> None:
    doc_cnt = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    cat_cnt = conn.execute("SELECT COUNT(DISTINCT category) FROM documents").fetchone()[0]
    avg_len = conn.execute("SELECT ROUND(AVG(LENGTH(content)), 1) FROM documents").fetchone()[0] or 0
    q_cnt = conn.execute("SELECT COUNT(*) FROM query_logs").fetchone()[0]
    run_cnt = conn.execute("SELECT COUNT(*) FROM eval_runs").fetchone()[0]
    print(f"主语料（documents）：{doc_cnt} 条 / {cat_cnt} 个分类（平均 {avg_len} 字/条）")
    print(f"查询日志：共 {q_cnt} 条 | 评测批次：{run_cnt} 次")
    rows = conn.execute(
        """
        SELECT status, COUNT(*) AS cnt, ROUND(AVG(latency_ms), 1) AS avg_ms
        FROM query_logs
        GROUP BY status
        ORDER BY cnt DESC
        """
    ).fetchall()
    if rows:
        print_table(["日志状态", "次数", "平均耗时(ms)"], rows)


def print_examples() -> None:
    print(
        """常用管理 SQL 示例（直接复制粘贴运行）：

1. 按分类统计语料数量
   SELECT category, COUNT(*) AS cnt FROM documents GROUP BY category ORDER BY cnt DESC;

2. 查看指定 id（如 #86 ToT/CoT）
   SELECT id, category, source, content FROM documents WHERE id = 86;

3. 在语料里按关键词搜索（像 SQL 版 Ctrl+F）
   SELECT id, LENGTH(content) AS len, content FROM documents WHERE content LIKE '%Rerank%' ORDER BY id;

4. 质量排查：找出最短或最长的 5 条语料
   SELECT id, LENGTH(content) AS len, content FROM documents ORDER BY len DESC LIMIT 5;

5. 查看最近 10 条提问与拦截结果
   SELECT id, created_at, status, top_score, latency_ms, top_chunk_ids, question
   FROM query_logs ORDER BY id DESC LIMIT 10;

6. 排查“擦边球”问题（向量分卡在 0.40 ~ 0.55 之间的高风险查询）
   SELECT created_at, status, top_score, question
   FROM query_logs WHERE top_score BETWEEN 0.40 AND 0.55 ORDER BY top_score;

7. 对比历次 eval_auto.py 回归成绩
   SELECT run_id, created_at, passed || '/' || total AS pass, top1, top3,
          guard_pass || '/' || guard_total AS guard, avg_ms
   FROM eval_runs ORDER BY run_id DESC;

8. 清理旧的空输入报错日志（先 SELECT 确认再 DELETE）
   DELETE FROM query_logs WHERE status = 'error_input';"""
    )


def run_sql(conn: sqlite3.Connection, sql: str) -> None:
    t0 = time.perf_counter()
    try:
        cur = conn.execute(sql)
        ms = (time.perf_counter() - t0) * 1000
        if cur.description is not None:
            headers = [d[0] for d in cur.description]
            rows = cur.fetchall()
            print_table(headers, rows)
            print(f"-> 共 {len(rows)} 行（{ms:.2f} ms）")
        else:
            first_word = sql.strip().split(None, 1)[0].rstrip(";").upper() if sql.strip() else ""
            if first_word in {"BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE"}:
                tx = "事务进行中" if conn.in_transaction else "无活动事务"
                print(f"-> 已执行 {first_word}（当前状态：{tx}，{ms:.2f} ms）")
            else:
                if not conn.in_transaction:
                    conn.commit()
                affected = cur.rowcount
                msg = f"影响 {affected} 行，" if affected >= 0 else ""
                print(f"-> 执行成功，{msg}{ms:.2f} ms")
    except sqlite3.Error as e:
        print(f"[SQL 错误] {e}")


def handle_dot(conn: sqlite3.Connection, cmd: str) -> bool:
    parts = cmd.strip().split()
    name = parts[0].lower()
    if name in {".quit", ".exit", "quit", "exit"}:
        return False
    if name == ".tables":
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        summary = [(t, conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]) for (t,) in rows]
        print_table(["表名", "行数"], summary)
        return True
    if name == ".stats":
        print_stats(conn)
        return True
    if name == ".examples":
        print_examples()
        return True
    if name == ".schema":
        if len(parts) >= 2:
            tbl = parts[1].strip(";")
            rows = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type IN ('table','index') AND tbl_name=? AND sql IS NOT NULL",
                (tbl,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type IN ('table','index') AND sql IS NOT NULL ORDER BY type DESC, name"
            ).fetchall()
        for (ddl,) in rows:
            print(ddl + ";\n")
        return True
    if name == ".help":
        print("快捷命令：.tables | .stats | .examples | .schema [表名] | .quit")
        return True
    print(f"未知命令：{cmd}（输入 .help 查看说明）")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG SQLite 管理终端")
    parser.add_argument("sql", nargs="?", default="", help="直接执行一条 SQL")
    parser.add_argument("--db", type=Path, default=None, help="指定 rag.db 路径")
    parser.add_argument("--stats", action="store_true", help="查看当前 RAG 数据总览")
    parser.add_argument("--examples", action="store_true", help="查看常用管理 SQL 示例")
    args = parser.parse_args()

    db_path = args.db or detect_default_db()
    if not db_path.exists():
        import rag_db

        rag_db.ensure_db(db_path)
        print(f"已初始化空数据库：{db_path}（启动网页版/容器并访问后会自动写入数据）")

    conn = sqlite3.connect(db_path, isolation_level=None, timeout=10)
    conn.execute("PRAGMA foreign_keys = ON;")

    try:
        if args.examples:
            print_examples()
            return 0
        if args.stats:
            print(f"数据库：{db_path}")
            print_stats(conn)
            return 0
        if args.sql.strip():
            run_sql(conn, args.sql.strip())
            return 0

        print("=" * 60)
        print(f"  RAG SQLite 管理终端 | {db_path}")
        print("  .stats 总览 | .examples 常用SQL | .tables 看表 | .quit 退出")
        print("=" * 60)
        print_stats(conn)
        print()

        buf: list[str] = []
        while True:
            try:
                line = input("rag-sql> " if not buf else "    ...> ")
            except (EOFError, KeyboardInterrupt):
                print("\n已退出。")
                break
            stripped = line.strip()
            if not buf and (stripped.startswith(".") or stripped.lower() in {"exit", "quit"}):
                if not handle_dot(conn, stripped):
                    print("再见！")
                    break
                continue
            if not buf and not stripped:
                continue
            buf.append(line)
            joined = "\n".join(buf)
            if sqlite3.complete_statement(joined):
                run_sql(conn, joined)
                buf.clear()
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
