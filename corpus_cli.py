"""RAG SQLite 语料迁移与参数化 CRUD 命令行工具（仅用 Python 标准库）。

用法示例：
  python corpus_cli.py migrate                                        # 幂等导入 我的资料.txt -> documents
  python corpus_cli.py count                                          # 查看总行数
  python corpus_cli.py get --id 86                                    # 查看指定 id 记录
  python corpus_cli.py add --content "内容" --category "测试"         # 新增一条
  python corpus_cli.py update --id 163 --content "新内容"             # 按 id 更新（打印前后对比）
  python corpus_cli.py delete --id 163                                # 按 id 删除（打印前后对比）
  python corpus_cli.py list-by-category --category "测试"             # 按分类列出
  python corpus_cli.py search --keyword "Rerank"                      # 按关键词搜索
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import rag_db


def _print_row(label: str, row: dict[str, Any] | None) -> None:
    if row is None:
        print(f"{label}：(不存在 / NULL)")
        return
    print(f"{label}：" + json.dumps(row, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG SQLite 语料迁移与 CRUD 工具")
    parser.add_argument("--db", type=Path, default=None, help="数据库路径（默认 RAG_DB_PATH 或 ./data/rag.db）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mig = sub.add_parser("migrate", help="幂等导入 txt 语料到 SQLite documents 表")
    p_mig.add_argument("--txt", type=Path, default=rag_db.DEFAULT_SEED_FILE, help="种子 txt 文件路径")
    p_mig.add_argument("--category", default=rag_db.DEFAULT_CATEGORY, help="导入时的默认分类")

    sub.add_parser("count", help="统计 documents 表总行数")

    p_get = sub.add_parser("get", help="按 id 查询单条记录")
    p_get.add_argument("--id", type=int, required=True)

    p_add = sub.add_parser("add", help="新增一条记录")
    p_add.add_argument("--content", required=True)
    p_add.add_argument("--category", default=rag_db.DEFAULT_CATEGORY)
    p_add.add_argument("--source", default="manual")
    p_add.add_argument("--id", type=int, default=None, help="可选：显式指定 id")

    p_upd = sub.add_parser("update", help="按单个 id 更新记录（打印更新前后）")
    p_upd.add_argument("--id", type=int, required=True)
    p_upd.add_argument("--content", default=None)
    p_upd.add_argument("--category", default=None)
    p_upd.add_argument("--source", default=None)

    p_del = sub.add_parser("delete", help="按单个 id 删除记录（打印删除前后）")
    p_del.add_argument("--id", type=int, required=True)

    p_cat = sub.add_parser("list-by-category", help="按分类列出记录")
    p_cat.add_argument("--category", required=True)

    p_srch = sub.add_parser("search", help="按关键词模糊搜索 content")
    p_srch.add_argument("--keyword", required=True)

    args = parser.parse_args()
    db_path = args.db or rag_db.get_default_db_path()

    try:
        if args.cmd == "migrate":
            inserted, total = rag_db.seed_from_txt(db_path, args.txt, category=args.category)
            print(f"数据库：{db_path}")
            print(f"迁移完成：本次新增 {inserted} 行，当前共 {total} 行")
            return 0

        if args.cmd == "count":
            print(rag_db.count_documents(db_path))
            return 0

        if args.cmd == "get":
            row = rag_db.get_document(db_path, args.id)
            _print_row(f"id={args.id}", row)
            return 0 if row is not None else 1

        if args.cmd == "add":
            row = rag_db.add_document(
                db_path,
                content=args.content,
                category=args.category,
                source=args.source,
                doc_id=args.id,
            )
            _print_row("新增后", row)
            return 0

        if args.cmd == "update":
            before, after = rag_db.update_document(
                db_path,
                args.id,
                content=args.content,
                category=args.category,
                source=args.source,
            )
            _print_row("更新前", before)
            _print_row("更新后", after)
            return 0

        if args.cmd == "delete":
            before = rag_db.delete_document(db_path, args.id)
            after = rag_db.get_document(db_path, args.id)
            _print_row("删除前", before)
            _print_row("删除后", after)
            return 0

        if args.cmd == "list-by-category":
            rows = rag_db.list_by_category(db_path, args.category)
            print(f"分类={args.category}，共 {len(rows)} 行：")
            for r in rows:
                _print_row(f"id={r['id']}", r)
            return 0

        if args.cmd == "search":
            rows = rag_db.search_by_keyword(db_path, args.keyword)
            print(f"关键词={args.keyword}，命中 {len(rows)} 行：")
            for r in rows:
                _print_row(f"id={r['id']}", r)
            return 0
    except (ValueError, LookupError) as e:
        print(f"错误：{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
