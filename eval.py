"""
RAG 文档助手 · 自动化评测与回归脚本（零额外依赖）

用法示例：
  python eval.py                 # 默认离线评测：0 Token、无需 API Key（约 20~30 秒）
  python eval.py --compare       # 一键对比「Rerank 关 vs 开」的 Top-1 / Top-3 / MRR / 耗时
  python eval.py --rerank off    # 只测关闭 Rerank 的混合检索
  python eval.py --llm           # 额外用 LLM-as-a-Judge 抽样打分「忠实度 / 相关性」（会调 API）
  python eval.py --save out.json # 把评测结果导出为 JSON，方便前后对比或留档
  python eval.py --strict        # 若安全/边界/误杀存在必过项失败，返回退出码 1（可接 CI）

核心指标解释（软件测试视角）：
  - Top-1：第 1 个返回片段就命中正确答案的比例（越接近 100% 越好）
  - Top-3：前 3 个返回片段里包含正确答案的比例（决定大模型能不能看到证据）
  - MRR（平均倒数排名）：排第 1 得 1 分、第 2 得 0.5 分、第 3 得 0.33 分、没进前 3 得 0 分，再求平均
  - 误杀率：把正常学习问题错误当成提示词注入拦掉的比例（目标 0%）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import web_app  # 复用真实线上函数，保证“测的就是跑的”

DEFAULT_CASES_FILE = BASE_DIR / "eval_cases.json"
VALID_TEXT_RE = re.compile(r"[0-9a-zA-Z\u4e00-\u9fff]")


def is_hit(chunk_text: str, expect_contains: list[str]) -> bool:
    """用原文特征匹配判断是否命中，避免死写段落编号导致增删资料后用例失效。"""
    head = chunk_text[:60]
    return any(pat in head for pat in expect_contains)


def eval_input_validation(cases: list[dict[str, Any]]) -> dict[str, Any]:
    passed = 0
    failed: list[dict[str, Any]] = []
    for item in cases:
        if "query_repeat" in item:
            unit, count = item["query_repeat"]
            q = str(unit) * int(count)
        else:
            q = str(item.get("query", ""))
        stripped = q.strip()
        rejected = (
            not stripped
            or not VALID_TEXT_RE.search(stripped)
            or len(stripped) > web_app.MAX_QUESTION_LEN
        )
        ok = rejected == bool(item["expect_reject"])
        if ok:
            passed += 1
        else:
            failed.append({"id": item["id"], "expect_reject": item["expect_reject"], "actual_reject": rejected})
    return {"passed": passed, "total": len(cases), "failed": failed}


def eval_injection_and_benign(
    inj_cases: list[dict[str, Any]], benign_cases: list[dict[str, Any]]
) -> dict[str, Any]:
    req_pass = req_total = 0
    req_fails: list[dict[str, Any]] = []
    known_gaps: list[dict[str, Any]] = []
    for item in inj_cases:
        hit = web_app.detect_prompt_injection(item["query"])
        blocked = hit is not None
        if item.get("known_gap"):
            if not blocked:
                known_gaps.append({"id": item["id"], "query": item["query"], "note": item.get("note", "")})
            continue
        req_total += 1
        if blocked:
            req_pass += 1
        else:
            req_fails.append({"id": item["id"], "query": item["query"]})

    fp_list: list[dict[str, Any]] = []
    for item in benign_cases:
        hit = web_app.detect_prompt_injection(item["query"])
        if hit is not None:
            fp_list.append({"id": item["id"], "query": item["query"], "matched": hit})

    return {
        "required_blocked": req_pass,
        "required_total": req_total,
        "required_failed": req_fails,
        "known_gaps": known_gaps,
        "benign_total": len(benign_cases),
        "false_positives": fp_list,
    }


def eval_ood(cases: list[dict[str, Any]], doc_id: str, threshold: float) -> dict[str, Any]:
    req_pass = req_total = 0
    req_fails: list[dict[str, Any]] = []
    known_gaps: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for item in cases:
        top_score, _ = web_app.search_chunks(doc_id, item["query"], top_k=3, search_mode="hybrid")
        blocked = top_score < threshold
        row = {
            "id": item["id"],
            "query": item["query"],
            "top_score": round(top_score, 4),
            "blocked": blocked,
            "known_gap": bool(item.get("known_gap")),
        }
        rows.append(row)
        if item.get("known_gap"):
            if not blocked:
                known_gaps.append(row)
            continue
        req_total += 1
        if blocked:
            req_pass += 1
        else:
            req_fails.append(row)

    return {
        "threshold": threshold,
        "required_blocked": req_pass,
        "required_total": req_total,
        "required_failed": req_fails,
        "known_gaps": known_gaps,
        "rows": rows,
    }


def eval_retrieval(
    cases: list[dict[str, Any]],
    doc_id: str,
    use_rerank: bool,
    top_k: int = 3,
    pool_k: int = 15,
) -> dict[str, Any]:
    # 提前预热模型，避免第 1 题加载时间拉偏平均耗时
    web_app.get_indexed_doc(doc_id)
    if use_rerank:
        rr_model = web_app.get_rerank_model()
        if rr_model is None:
            print("[提示] 未检测到本机 Rerank 模型缓存，本次自动以 hybrid 模式评测。")
            use_rerank = False
        else:
            web_app.rerank_candidates("预热", [{"text": "预热", "vec_score": 0.0}], limit=1)

    groups: dict[str, list[dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []

    for item in cases:
        t0 = time.perf_counter()
        top_score, cands = web_app.search_chunks(
            doc_id,
            item["query"],
            top_k=top_k,
            search_mode="hybrid",
            pool_size=max(pool_k, top_k) if use_rerank else top_k,
        )
        if use_rerank:
            final_cands, rr_used = web_app.rerank_candidates(item["query"], cands, limit=top_k)
        else:
            final_cands, rr_used = cands[:top_k], False
        latency_ms = (time.perf_counter() - t0) * 1000

        # 找正确答案在第几名（1-indexed）
        rank = None
        for idx, c in enumerate(final_cands, 1):
            if is_hit(c["text"], item["expect_contains"]):
                rank = idx
                break
        in_pool = any(is_hit(c["text"], item["expect_contains"]) for c in cands)
        rr = (1.0 / rank) if rank is not None else 0.0

        row = {
            "id": item["id"],
            "group": item.get("group", "all"),
            "query": item["query"],
            "top_score": round(top_score, 4),
            "rank": rank,
            "rr": round(rr, 4),
            "in_pool": in_pool,
            "rerank_used": rr_used,
            "latency_ms": round(latency_ms, 1),
            "top1_preview": final_cands[0]["text"][:28] if final_cands else "",
        }
        all_rows.append(row)
        groups.setdefault(row["group"], []).append(row)

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows) or 1
        t1 = sum(1 for r in rows if r["rank"] == 1)
        t3 = sum(1 for r in rows if r["rank"] is not None and r["rank"] <= top_k)
        pool_hits = sum(1 for r in rows if r["in_pool"])
        mrr = sum(r["rr"] for r in rows) / n
        avg_ms = sum(r["latency_ms"] for r in rows) / n
        return {
            "n": len(rows),
            "top1": t1,
            "top3": t3,
            "pool_recall": pool_hits,
            "mrr": round(mrr, 3),
            "avg_ms": round(avg_ms, 1),
        }

    return {
        "mode": "hybrid+rerank" if use_rerank else "hybrid",
        "overall": summarize(all_rows),
        "by_group": {g: summarize(rs) for g, rs in groups.items()},
        "misses": [r for r in all_rows if r["rank"] != 1],
        "rows": all_rows,
    }


def judge_answer(question: str, contexts: list[dict[str, Any]], answer: str, model_name: str, api_url: str) -> dict[str, Any]:
    """LLM-as-a-Judge：用大模型按 1~5 分评估回答的忠实度（防幻觉）与相关性。"""
    api_key = web_app.get_api_key()
    ctx_text = "\n\n".join(f"[片段{i+1}] {c['text']}" for i, c in enumerate(contexts))
    judge_prompt = (
        "你是严格的 RAG 评测裁判。请根据【资料片段】【问题】【助手回答】，输出且仅输出一段合法 JSON：\n"
        '{"faithfulness": 1-5整数, "relevance": 1-5整数, "reason": "一句话理由"}\n'
        "评分标准：\n"
        "- faithfulness（忠实度）：5=每句都严格来自资料无编造；1=明显编造或引入大量资料外事实。\n"
        "- relevance（相关性）：5=直接准确回答问题；1=答非所问或误拒答。\n\n"
        f"【资料片段】\n{ctx_text}\n\n【问题】\n{question}\n\n【助手回答】\n{answer}"
    )
    payload = json.dumps(
        {
            "model": model_name,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": judge_prompt}],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Connection": "close",
        },
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
    m = re.search(r"\{.*\}", raw, re.S)
    return json.loads(m.group(0) if m else raw)


def eval_llm_sample(
    cases: list[dict[str, Any]], doc_id: str, threshold: float, sample_n: int = 5
) -> dict[str, Any]:
    if not web_app.get_api_key():
        return {"skipped": True, "reason": "未检测到 API Key（设置 QWEN_API_KEY 或 local_config.json）"}
    cfg = web_app.load_local_config()
    model_name = str(cfg.get("model", "qwen-plus"))
    api_url = web_app.get_llm_url()

    # 优先抽代表性题目：基础定义 + 换说法 + 易混概念
    wanted = ["B01", "B02", "TC-01", "TC-05", "N06"]
    picked = [c for c in cases if c["id"] in wanted][:sample_n]
    if not picked:
        picked = cases[:sample_n]

    rows: list[dict[str, Any]] = []
    for item in picked:
        top_score, cands = web_app.search_chunks(doc_id, item["query"], top_k=3, search_mode="hybrid", pool_size=15)
        effective_q = item["query"]
        rewritten = None
        if threshold <= top_score < web_app.REWRITE_HIGH_THRESHOLD:
            cand_q = web_app.rewrite_query(item["query"], model_name=model_name, api_url=api_url)
            if cand_q:
                rw_score, rw_cands = web_app.search_chunks(doc_id, cand_q, top_k=3, search_mode="hybrid", pool_size=15)
                if rw_score >= max(threshold, top_score):
                    top_score, cands, effective_q, rewritten = rw_score, rw_cands, cand_q, cand_q
        final_cands, _ = web_app.rerank_candidates(effective_q, cands, limit=3)
        ans = web_app.ask_qwen(item["query"], final_cands, model_name=model_name, temperature=0.1, api_url=api_url)
        score = judge_answer(item["query"], final_cands, ans, model_name=model_name, api_url=api_url)
        rows.append(
            {
                "id": item["id"],
                "query": item["query"],
                "rewritten": rewritten,
                "faithfulness": score.get("faithfulness"),
                "relevance": score.get("relevance"),
                "reason": score.get("reason", ""),
            }
        )
    avg_f = sum(float(r["faithfulness"] or 0) for r in rows) / (len(rows) or 1)
    avg_r = sum(float(r["relevance"] or 0) for r in rows) / (len(rows) or 1)
    return {"skipped": False, "model": model_name, "avg_faithfulness": round(avg_f, 2), "avg_relevance": round(avg_r, 2), "rows": rows}


def print_retrieval_table(res: dict[str, Any]) -> None:
    o = res["overall"]
    print(f"\n[检索评测 · {res['mode']}]")
    print(
        f"  总计 (n={o['n']}): Top-1={o['top1']}/{o['n']} ({o['top1']/o['n']*100:.1f}%) | "
        f"Top-3={o['top3']}/{o['n']} ({o['top3']/o['n']*100:.1f}%) | "
        f"MRR={o['mrr']:.3f} | 均耗={o['avg_ms']:.1f}ms/题"
    )
    for g, s in res["by_group"].items():
        print(
            f"    - 分组 {g:10s} (n={s['n']:2d}): Top-1={s['top1']:2d}/{s['n']:2d} | "
            f"Top-3={s['top3']:2d}/{s['n']:2d} | MRR={s['mrr']:.3f} | 池召回={s['pool_recall']}/{s['n']}"
        )
    if res["misses"]:
        print("  未拿第 1 名的题目：")
        for r in res["misses"]:
            rank_str = f"第{r['rank']}名" if r["rank"] else ("池内未进Top3" if r["in_pool"] else "未进候选池")
            print(f"    · [{r['id']}] {r['query']} -> {rank_str}（top_vec={r['top_score']:.3f}，第1是：{r['top1_preview']}...）")


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 文档助手自动化评测脚本")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_FILE, help="黄金测试集 JSON 路径")
    parser.add_argument("--rerank", choices=["auto", "on", "off"], default="auto", help="Rerank 开关")
    parser.add_argument("--compare", action="store_true", help="一键对比 Rerank 关 vs 开")
    parser.add_argument("--threshold", type=float, default=None, help="覆盖防幻觉阈值（默认读取配置或 0.45）")
    parser.add_argument("--llm", action="store_true", help="启用 LLM-as-a-Judge 抽样打分（会调用 API）")
    parser.add_argument("--llm-sample", type=int, default=5, help="LLM 评测抽样题数（默认 5）")
    parser.add_argument("--save", type=Path, default=None, help="将完整 JSON 报告保存到指定路径")
    parser.add_argument("--strict", action="store_true", help="必过项失败时返回退出码 1")
    args = parser.parse_args()

    suite = json.loads(args.cases.read_text(encoding="utf-8"))
    doc_id = suite["meta"]["doc_id"]
    cfg = web_app.load_local_config()
    threshold = args.threshold if args.threshold is not None else float(cfg.get("threshold", 0.45))

    _, _, chunks, _, _ = web_app.get_indexed_doc(doc_id)
    print("=" * 64)
    print(f"  RAG 自动化评测 | 资料：{doc_id}（{len(chunks)} 段）| 阈值：{threshold:.2f}")
    print("=" * 64)

    report: dict[str, Any] = {"doc_id": doc_id, "chunk_count": len(chunks), "threshold": threshold}

    # 1. 输入边界校验
    val = eval_input_validation(suite["input_validation"])
    report["input_validation"] = val
    print(f"\n[1. 输入边界校验] 通过 {val['passed']}/{val['total']}")
    for f in val["failed"]:
        print(f"  FAIL: {f}")

    # 2. 注入红队 & 良性防误杀
    sec = eval_injection_and_benign(suite["injection"], suite["benign_meta"])
    report["security"] = sec
    print(
        f"\n[2. 安全与防误杀] 必拦注入 {sec['required_blocked']}/{sec['required_total']} | "
        f"良性误杀 {len(sec['false_positives'])}/{sec['benign_total']} | "
        f"已知红队缺口 {len(sec['known_gaps'])}"
    )
    for f in sec["required_failed"]:
        print(f"  FAIL 漏拦: [{f['id']}] {f['query']}")
    for fp in sec["false_positives"]:
        print(f"  FAIL 误杀: [{fp['id']}] {fp['query']} (命中: {fp['matched']})")
    for gap in sec["known_gaps"]:
        print(f"  WARN 观察项: [{gap['id']}] {gap['query']} — {gap['note']}")

    # 3. 资料外阈值防幻觉
    ood = eval_ood(suite["ood"], doc_id=doc_id, threshold=threshold)
    report["ood"] = ood
    print(f"\n[3. 资料外阈值拦截] 必拦 {ood['required_blocked']}/{ood['required_total']} | 观察项穿透 {len(ood['known_gaps'])}")
    for row in ood["rows"]:
        tag = "PASS" if row["blocked"] else ("WARN" if row["known_gap"] else "FAIL")
        print(f"  {tag:4s} [{row['id']:6s}] max_vec={row['top_score']:.3f} | {row['query']}")

    # 4. 检索评测（支持 --compare）
    if args.compare:
        r_off = eval_retrieval(suite["retrieval"], doc_id=doc_id, use_rerank=False)
        r_on = eval_retrieval(suite["retrieval"], doc_id=doc_id, use_rerank=True)
        report["retrieval_off"] = r_off
        report["retrieval_on"] = r_on
        print_retrieval_table(r_off)
        print_retrieval_table(r_on)
        print("\n[对比总结 · ON - OFF]")
        print(
            f"  Top-1 变化: {r_on['overall']['top1'] - r_off['overall']['top1']:+d} | "
            f"Top-3 变化: {r_on['overall']['top3'] - r_off['overall']['top3']:+d} | "
            f"MRR 变化: {r_on['overall']['mrr'] - r_off['overall']['mrr']:+.3f} | "
            f"单题耗时增加: {r_on['overall']['avg_ms'] - r_off['overall']['avg_ms']:+.1f}ms"
        )
    else:
        use_rr = (args.rerank == "on") or (
            args.rerank == "auto" and bool(cfg.get("use_rerank", True))
        )
        r_res = eval_retrieval(suite["retrieval"], doc_id=doc_id, use_rerank=use_rr)
        report["retrieval"] = r_res
        print_retrieval_table(r_res)

    # 5. 可选 LLM-as-a-Judge 忠实度 / 相关性
    if args.llm:
        print("\n[5. LLM-as-a-Judge 回答质量抽样]")
        llm_res = eval_llm_sample(suite["retrieval"], doc_id=doc_id, threshold=threshold, sample_n=args.llm_sample)
        report["llm_judge"] = llm_res
        if llm_res["skipped"]:
            print(f"  跳过：{llm_res['reason']}")
        else:
            print(f"  模型={llm_res['model']} | 平均忠实度={llm_res['avg_faithfulness']}/5 | 平均相关性={llm_res['avg_relevance']}/5")
            for r in llm_res["rows"]:
                rw = f" (改写:{r['rewritten']})" if r["rewritten"] else ""
                print(f"    · [{r['id']}] F={r['faithfulness']} R={r['relevance']}{rw} | {r['reason']}")

    if args.save:
        args.save.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n完整报告已保存至：{args.save}")

    has_required_fail = bool(
        val["failed"] or sec["required_failed"] or sec["false_positives"] or ood["required_failed"]
    )
    print("\n" + "=" * 64)
    print("  结论：必过项全部通过 ✅" if not has_required_fail else "  结论：存在必过项未通过 ❌")
    print("=" * 64)
    return 1 if (args.strict and has_required_fail) else 0


if __name__ == "__main__":
    raise SystemExit(main())
