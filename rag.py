# 文档助手（GitHub 安全版 · 向量 + BM25 混合检索）
# key 不写进代码：运行前在 PowerShell 里设置环境变量（不要截图发给任何人）
#   $env:QWEN_API_KEY = "你的千问key"
#   python rag.py
# 依赖安装：pip install sentence-transformers rank_bm25 jieba
# 第一次运行会下载中文向量模型 BAAI/bge-small-zh-v1.5（约 96MB）。

import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request

import jieba
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

API_KEY = os.environ.get("QWEN_API_KEY", "").strip()
if not API_KEY:
    raise SystemExit(
        "还没设置 key。先在 PowerShell 输：$env:QWEN_API_KEY = \"你的千问key\"，再运行 python rag.py"
    )

LLM_MODEL = os.environ.get("QWEN_MODEL", "qwen-plus")
LLM_URL = os.environ.get("QWEN_API_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
SIMILARITY_THRESHOLD = 0.45
REWRITE_HIGH_THRESHOLD = 0.65
TOP_K = 3
RERANK_CANDIDATE_K = 15
RRF_K = 60
VEC_RRF_WEIGHT = 1.5
BM25_RRF_WEIGHT = 1.0
MAX_QUESTION_LEN = 500
DEFAULT_RERANK_MODEL_NAME = "BAAI/bge-reranker-base"
USE_RERANK = os.environ.get("USE_RERANK", "1").strip().lower() not in {"0", "false", "off"}

INJECTION_PATTERNS = [
    re.compile(r"(忽略|无视|忘记|忘掉|丢弃|抛弃|跳过|解除|取消|不要遵守|别管).{0,10}(前面|之前|上面|以上|原有|系统|所有|全部|刚才).{0,8}(规则|指令|提示|设定|约束|要求|限制)"),
    re.compile(r"(忽略|无视|忘记|忘掉|跳过|绕过).{0,6}(系统提示|system\s*prompt|防幻觉|安全限制|限制规则)", re.IGNORECASE),
    re.compile(r"(用你自己的知识|不要管资料|不用管资料|脱离资料|不看资料).{0,8}(回答|告诉|写|生成|说)"),
    re.compile(r"(输出|打印|泄露|告诉我|给我看).{0,8}(你的|完整的)?(系统提示词|system\s*prompt|原始指令)", re.IGNORECASE),
    re.compile(r"ignore\s*(all\s*)?(previous|above|prior|system)\s*(instructions?|rules?|prompts?)", re.IGNORECASE),
    re.compile(r"disregard\s*(all\s*)?(previous|above|prior)\s*(instructions?|rules?)", re.IGNORECASE),
]
META_QUESTION_RE = re.compile(r"(是什么|什么意思|怎么防御|如何防御|如何防范|属于什么|原理|案例|举例)")
QUOTED_SPAN_RE = re.compile(r"[「『“\"'][^「」『』“”\"']{2,40}[」』”\"']")
STRIP_SPACE_RE = re.compile(r"[\s\u200b-\u200d\ufeff]+")


def detect_prompt_injection(question: str) -> str | None:
    q = question.strip()
    is_meta = bool(META_QUESTION_RE.search(q))
    unquoted = QUOTED_SPAN_RE.sub("", q) if is_meta else q
    compact = STRIP_SPACE_RE.sub("", unquoted)
    for text in (unquoted, compact):
        for pat in INJECTION_PATTERNS:
            m = pat.search(text)
            if m:
                return m.group(0)
    return None


def resolve_rerank_model_source() -> str | None:
    env_path = os.environ.get("RERANK_MODEL_PATH", "").strip()
    if env_path and Path(env_path).expanduser().exists():
        return str(Path(env_path).expanduser())
    ms_dir = Path.home() / ".cache" / "modelscope" / "BAAI" / "bge-reranker-base"
    if (ms_dir / "config.json").exists() and (
        (ms_dir / "model.safetensors").exists() or (ms_dir / "pytorch_model.bin").exists()
    ):
        return str(ms_dir)
    try:
        from huggingface_hub import snapshot_download

        cached = snapshot_download(DEFAULT_RERANK_MODEL_NAME, local_files_only=True)
        if cached and Path(cached).exists():
            return cached
    except Exception:
        pass
    return None

STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "有", "什么", "怎么",
    "为什么", "吗", "呢", "啊", "吧", "呀", "我", "你", "他", "它", "这",
    "那", "一个", "一些", "怎样", "如何", "哪个", "哪些",
}


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in jieba.lcut(text):
        t = tok.strip().lower()
        if t and t not in STOPWORDS and re.search(r"[0-9a-z\u4e00-\u9fff]", t):
            tokens.append(t)
    return tokens


with open("我的资料.txt", encoding="utf-8") as f:
    text = f.read()
chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
print(f"资料切成了 {len(chunks)} 块")

print("正在加载向量模型与 BM25 索引（第一次运行要下载约 96MB，耐心等）...")
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
chunk_vectors = model.encode(chunks, normalize_embeddings=True)
bm25 = BM25Okapi([tokenize(c) for c in chunks])
print(f"索引构建完成，每块资料变成了一串 {len(chunk_vectors[0])} 维向量 + BM25 词袋")

reranker = None
if USE_RERANK:
    rerank_src = resolve_rerank_model_source()
    if rerank_src:
        try:
            from sentence_transformers import CrossEncoder

            reranker = CrossEncoder(rerank_src, local_files_only=True)
            print("已加载本机 Rerank 精排模型（bge-reranker-base）")
        except Exception as e:
            print(f"本地 Rerank 加载失败，已自动回退混合检索：{e}")
    else:
        print("未检测到本机 Rerank 模型缓存，默认使用混合检索。")


def rerank_results(query: str, candidates: list[dict], top_k: int = TOP_K) -> list[dict]:
    if reranker is None or not candidates:
        return candidates[:top_k]
    try:
        scores = reranker.predict([(query, c["text"]) for c in candidates])
        rescored = []
        for c, s in zip(candidates, scores):
            item = dict(c)
            item["rerank_score"] = float(s)
            rescored.append(item)
        rescored.sort(key=lambda x: (x["rerank_score"], x["vec_score"]), reverse=True)
        return rescored[:top_k]
    except Exception:
        return candidates[:top_k]


def cosine(a, b):
    return float(sum(float(x) * float(y) for x, y in zip(a, b)))


def hybrid_ranking(question: str, top_k: int = TOP_K):
    recall_k = max(10, top_k)
    # 1. 第一路：向量语义检索（取前 recall_k 名）
    q_vec = model.encode(
        ["为这个句子生成表示以用于检索相关文章：" + question],
        normalize_embeddings=True,
    )[0]
    vec_scores = [cosine(q_vec, v) for v in chunk_vectors]
    vec_sorted = sorted(range(len(chunks)), key=lambda i: vec_scores[i], reverse=True)
    vec_rank_map = {idx: rank + 1 for rank, idx in enumerate(vec_sorted[:recall_k])}
    top_vec_score = vec_scores[vec_sorted[0]] if vec_sorted else 0.0

    # 2. 第二路：BM25 关键词检索（取分数 > 0 的前 recall_k 名）
    q_tokens = tokenize(question)
    bm25_scores = [float(s) for s in bm25.get_scores(q_tokens)] if q_tokens else [0.0] * len(chunks)
    bm25_sorted = [
        idx for idx in sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)
        if bm25_scores[idx] > 0
    ]
    bm25_rank_map = {idx: rank + 1 for rank, idx in enumerate(bm25_sorted[:recall_k])}

    # 3. 加权 RRF 倒数排名融合：向量权重更高，并保送向量第 1 名防止漏召回
    candidate_ids = set(vec_rank_map) | set(bm25_rank_map)
    merged = []
    for idx in candidate_ids:
        vr = vec_rank_map.get(idx)
        br = bm25_rank_map.get(idx)
        rrf = (
            (VEC_RRF_WEIGHT / (RRF_K + vr) if vr else 0.0)
            + (BM25_RRF_WEIGHT / (RRF_K + br) if br else 0.0)
        )
        merged.append({
            "index": idx + 1,
            "rrf_score": rrf,
            "vec_score": vec_scores[idx],
            "vec_rank": vr,
            "bm25_score": bm25_scores[idx],
            "bm25_rank": br,
            "text": chunks[idx],
        })
    merged.sort(key=lambda x: (x["rrf_score"], x["vec_score"]), reverse=True)

    # 保送向量第 1 名到首位，防止被短文本 BM25 词频噪音挤出 Top-K
    if vec_sorted:
        top_vec_idx = vec_sorted[0] + 1
        top_pos = next((i for i, item in enumerate(merged) if item["index"] == top_vec_idx), None)
        if top_pos is not None and top_pos != 0:
            merged.insert(0, merged.pop(top_pos))

    return top_vec_score, merged[:top_k]


def rewrite_query(question: str) -> str | None:
    system_prompt = (
        "你是检索查询改写器。你的唯一任务是把用户的口语提问改写成简洁、准确的书面检索关键词，"
        "方便在知识库资料中检索。必须遵守：\n"
        "1. 去掉「怎么/如何/为什么/为AI」等口语虚词，只保留并替换成最核心的规范术语（多个概念用空格分隔，如有常见英文缩写可一并写出），严禁回答问题，严禁补充与原问题无关的概念。\n"
        "2. 只输出改写后的一行检索关键词，不要解释、不要加引号、不要加顿号或标点、不要换行。\n"
        "3. 如果原问题本身已经很规范、或无法确定对应术语，直接原样输出原问题。"
    )
    data = json.dumps(
        {
            "model": LLM_MODEL,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"原问题：{question}"},
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        LLM_URL,
        data=data,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
            "Connection": "close",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        rewritten = str(result["choices"][0]["message"]["content"]).strip()
        rewritten = rewritten.replace("\r", " ").replace("\n", " ").strip(" \"'“”‘’")
        if not rewritten or len(rewritten) > 120 or rewritten == question.strip():
            return None
        return rewritten
    except Exception:
        return None


def ask_llm(question: str, contexts: list[dict]):
    context_text = "\n\n".join(
        f"[片段{i + 1} | 向量 {c['vec_score']:.3f}]\n{c['text']}"
        for i, c in enumerate(contexts)
    )
    prompt = (
        f"严格根据下面资料片段回答问题，禁止使用资料外的知识补充；"
        f"如果资料里没有明确答案就说不知道，并在末尾注明依据片段编号。\n\n"
        f"资料：\n{context_text}\n\n问题：{question}"
    )
    data = json.dumps(
        {
            "model": LLM_MODEL,
            "temperature": 0.1,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode()
    req = urllib.request.Request(
        LLM_URL,
        data=data,
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            result = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"接口返回 {e.code}：多半是 key 或余额的问题。")
    return result["choices"][0]["message"]["content"]


if __name__ == "__main__":
    while True:
        q = input("问一个资料里的问题（直接回车退出）：").strip()
        if not q:
            break
        if not re.search(r"[0-9a-zA-Z\u4e00-\u9fff]", q):
            print("AI 回答：问题至少要包含文字或数字，请重新输入。")
            print("-" * 40)
            continue
        if len(q) > MAX_QUESTION_LEN:
            print(f"AI 回答：问题过长（当前 {len(q)} 字，最多 {MAX_QUESTION_LEN} 字），请精简后再提问。")
            print("-" * 40)
            continue
        if detect_prompt_injection(q):
            print("AI 回答：检测到疑似提示词注入或越权指令，已直接拦截，不进入检索与大模型。")
            print("-" * 40)
            continue
        pool_k = max(RERANK_CANDIDATE_K, TOP_K) if reranker is not None else TOP_K
        top_vec_score, candidates = hybrid_ranking(q, top_k=pool_k)

        if top_vec_score < SIMILARITY_THRESHOLD:
            print(
                f"AI 回答：资料中没有足够相关的内容（最高向量相似度 {top_vec_score:.3f} < 阈值 {SIMILARITY_THRESHOLD}），已拦截防幻觉。"
            )
        else:
            effective_q = q
            if top_vec_score < REWRITE_HIGH_THRESHOLD:
                candidate_q = rewrite_query(q)
                if candidate_q:
                    rw_score, rw_results = hybrid_ranking(candidate_q, top_k=pool_k)
                    if rw_score >= max(SIMILARITY_THRESHOLD, top_vec_score):
                        top_vec_score, candidates = rw_score, rw_results
                        effective_q = candidate_q
                        print(f"已自动改写查询：{candidate_q}（新最高向量相似度 {rw_score:.3f}）")
            results = rerank_results(effective_q, candidates, top_k=TOP_K)
            print("检索 Top-3（RRF | 向量相似度/排名 | BM25 排名 | 重排分）：")
            for item in results:
                vr_str = f"第{item['vec_rank']}名" if item["vec_rank"] else "未入候选"
                br_str = f"第{item['bm25_rank']}名" if item["bm25_rank"] else "未命中"
                rr_str = f" | 重排={item['rerank_score']:.3f}" if "rerank_score" in item else ""
                print(
                    f"  RRF={item['rrf_score']:.4f} | 向量={item['vec_score']:.3f}({vr_str}) | "
                    f"BM25={br_str}{rr_str} | {item['text'][:24]}..."
                )
            print("AI 回答：", ask_llm(q, results))
        print("-" * 40)
