"""
本地 RAG 文档助手 Web 外壳服务端（零额外第三方依赖，仅用 Python 标准库 + sentence-transformers）。

特点：
1. 严格防幻觉：支持相似度阈值拦截、Top-K 多段拼接、temperature=0.1、System Prompt 强约束 + 原文出处返回。
2. 电脑 / 手机通用：默认绑定 127.0.0.1（本机直接免密使用）；加 --lan 参数可开启局域网访问并启用访问口令保护。
3. 安全不泄露 Key：支持环境变量 QWEN_API_KEY 或界面保存至本地 local_config.json（已加入 .gitignore）。
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import re
import secrets
import signal
import socket
import socketserver
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

import jieba
from rank_bm25 import BM25Okapi

import rag_db

BASE_DIR = Path(__file__).resolve().parent
_ENV_DATA_DIR = os.environ.get("RAG_DATA_DIR", "").strip()
DATA_DIR = Path(_ENV_DATA_DIR).expanduser() if _ENV_DATA_DIR else BASE_DIR
UI_FILE = BASE_DIR / "web_ui.html"
CONFIG_FILE = DATA_DIR / "local_config.json"
USER_DOCS_DIR = DATA_DIR / "user_docs"
LOG_FILE = DATA_DIR / "rag_server.log"
DB_FILE = rag_db.get_default_db_path()
DEFAULT_DOC = "我的资料.txt"
DEFAULT_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
DEFAULT_RERANK_MODEL_NAME = "BAAI/bge-reranker-base"
DEFAULT_LLM_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
RRF_K = 60
VEC_RRF_WEIGHT = 1.5
BM25_RRF_WEIGHT = 1.0
RERANK_CANDIDATE_K = 15
MAX_QUESTION_LEN = 500
REWRITE_HIGH_THRESHOLD = 0.65
STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "有", "什么", "怎么",
    "为什么", "吗", "呢", "啊", "吧", "呀", "我", "你", "他", "它", "这",
    "那", "一个", "一些", "怎样", "如何", "哪个", "哪些",
}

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
    """检测命令式提示词注入或越权指令；去空白/零宽字符防空格绕过，同时避免误杀带引号的正常学习提问。"""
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


def tokenize_zh(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in jieba.lcut(text):
        t = tok.strip().lower()
        if t and t not in STOPWORDS and re.search(r"[0-9a-z\u4e00-\u9fff]", t):
            tokens.append(t)
    return tokens

# 全局运行状态
_STATE_LOCK = threading.Lock()
_RERANK_LOCK = threading.Lock()
_EMBED_MODEL: Any = None
_RERANK_MODEL: Any = None
_RERANK_LOAD_FAILED: bool = False
_DOC_CACHE: dict[str, dict[str, Any]] = {}
_LAN_PASSCODE: str = ""
_LAN_MODE: bool = False
_SERVER_INSTANCE: Any = None


def is_shutdown_allowed() -> bool:
    return os.environ.get("RAG_DISABLE_SHUTDOWN", "0").strip().lower() not in {"1", "true", "yes", "on"}


def ensure_stdio() -> None:
    """pythonw 无黑框运行时 stdout/stderr 为 None，重定向到本地日志文件防止第三方库报错。"""
    if sys.stdout is None or sys.stderr is None:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        log_fp = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_fp
        if sys.stderr is None:
            sys.stderr = log_fp


def load_local_config() -> dict[str, Any]:
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_local_config(updates: dict[str, Any]) -> dict[str, Any]:
    cfg = load_local_config()
    cfg.update(updates)
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg


def get_api_key() -> str:
    env_key = os.environ.get("QWEN_API_KEY", "").strip()
    if env_key:
        return env_key
    return str(load_local_config().get("qwen_api_key", "")).strip()


def get_llm_url() -> str:
    env_url = os.environ.get("QWEN_API_URL", "").strip()
    if env_url:
        return env_url
    cfg_url = str(load_local_config().get("api_url", "")).strip()
    return cfg_url or DEFAULT_LLM_URL


def mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:5]}...{key[-4:]}"


def get_embed_model() -> Any:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        with _STATE_LOCK:
            if _EMBED_MODEL is None:
                print(f"[RAG] 正在加载向量模型 {DEFAULT_MODEL_NAME}（首次运行需下载约 96MB）...")
                from sentence_transformers import SentenceTransformer

                _EMBED_MODEL = SentenceTransformer(DEFAULT_MODEL_NAME)
                print("[RAG] 向量模型加载完成。")
    return _EMBED_MODEL


def resolve_rerank_model_source() -> str | None:
    """仅检测本机已有 Rerank 模型缓存（不触发联网下载，且不写死个人路径）。"""
    env_path = os.environ.get("RERANK_MODEL_PATH", "").strip()
    if env_path:
        p = Path(env_path).expanduser()
        if p.exists():
            return str(p)

    # 优先检测常见本地缓存目录（魔搭 ModelScope 缓存，支持 MODELSCOPE_CACHE 环境变量）
    ms_root_env = os.environ.get("MODELSCOPE_CACHE", "").strip()
    ms_root = Path(ms_root_env).expanduser() if ms_root_env else (Path.home() / ".cache" / "modelscope")
    ms_dir = ms_root / "BAAI" / "bge-reranker-base"
    if (ms_dir / "config.json").exists() and (
        (ms_dir / "model.safetensors").exists() or (ms_dir / "pytorch_model.bin").exists()
    ):
        return str(ms_dir)

    # 其次检测 HuggingFace 本机缓存（严格 local_files_only=True，绝不联网卡顿）
    try:
        from huggingface_hub import snapshot_download

        cached = snapshot_download(DEFAULT_RERANK_MODEL_NAME, local_files_only=True)
        if cached and Path(cached).exists():
            return cached
    except Exception:
        pass
    return None


def get_rerank_model() -> Any:
    """懒加载本地 Rerank 模型；未缓存或加载失败时返回 None 自动回退。"""
    global _RERANK_MODEL, _RERANK_LOAD_FAILED
    if _RERANK_MODEL is not None:
        return _RERANK_MODEL
    if _RERANK_LOAD_FAILED:
        return None

    source = resolve_rerank_model_source()
    if not source:
        return None

    with _STATE_LOCK:
        if _RERANK_MODEL is not None:
            return _RERANK_MODEL
        if _RERANK_LOAD_FAILED:
            return None
        try:
            print(f"[RAG] 正在加载本地 Rerank 模型（{DEFAULT_RERANK_MODEL_NAME}）...")
            from sentence_transformers import CrossEncoder

            _RERANK_MODEL = CrossEncoder(source, local_files_only=True)
            print("[RAG] 本地 Rerank 模型加载完成。")
        except Exception as e:
            _RERANK_LOAD_FAILED = True
            print(f"[RAG] 本地 Rerank 模型加载失败，已自动回退混合检索：{type(e).__name__}: {e}")
            return None
    return _RERANK_MODEL


def rerank_candidates(
    query: str, candidates: list[dict[str, Any]], limit: int
) -> tuple[list[dict[str, Any]], bool]:
    """用本地 CrossEncoder 对候选片段重排序；失败或无模型时回退原顺序。"""
    if not candidates:
        return [], False
    model = get_rerank_model()
    if model is None:
        return candidates[:limit], False
    try:
        pairs = [(query, c["text"]) for c in candidates]
        with _RERANK_LOCK:
            scores = model.predict(pairs)
        rescored: list[dict[str, Any]] = []
        for c, s in zip(candidates, scores):
            item = dict(c)
            item["rerank_score"] = round(float(s), 4)
            rescored.append(item)
        rescored.sort(key=lambda x: (x["rerank_score"], x["vec_score"]), reverse=True)
        return rescored[:limit], True
    except Exception as e:
        print(f"[RAG] Rerank 推理失败，已回退混合检索：{type(e).__name__}: {e}")
        return candidates[:limit], False


def list_available_docs() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    # 根目录示例资料（*.txt / *.md，排除说明文件）
    for p in sorted(BASE_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in {".txt", ".md"}:
            if p.name.lower() in {"readme.md", "requirements.txt"} or "上传github" in p.name.lower():
                continue
            docs.append({"id": f"root:{p.name}", "name": p.name, "source": "项目示例", "path": p})

    # 用户上传/新增的私人资料（位于 user_docs/，已在 .gitignore 中忽略）
    if USER_DOCS_DIR.exists():
        for p in sorted(USER_DOCS_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in {".txt", ".md"}:
                docs.append({"id": f"user:{p.name}", "name": p.name, "source": "我的资料", "path": p})
    # 确保默认主语料在仅有 SQLite 数据库时也能列出
    default_doc_id = f"root:{DEFAULT_DOC}"
    if not any(d["id"] == default_doc_id for d in docs):
        if (BASE_DIR / DEFAULT_DOC).exists() or DB_FILE.exists():
            docs.insert(
                0,
                {"id": default_doc_id, "name": DEFAULT_DOC, "source": "项目示例", "path": BASE_DIR / DEFAULT_DOC},
            )
    return docs


def resolve_doc_path(doc_id: str) -> Path | None:
    for item in list_available_docs():
        if item["id"] == doc_id:
            return item["path"]
    # 兜底支持直接传文件名
    for item in list_available_docs():
        if item["name"] == doc_id:
            return item["path"]
    return None


def split_chunks(text: str) -> list[str]:
    """按空行切分段落；若长段落超过 500 字，进一步按句号/换行滑窗切分。"""
    raw_blocks = [c.strip() for c in text.replace("\r\n", "\n").split("\n\n") if c.strip()]
    chunks: list[str] = []
    for block in raw_blocks:
        if len(block) <= 500:
            chunks.append(block)
        else:
            start = 0
            while start < len(block):
                end = start + 450
                chunks.append(block[start:end].strip())
                if end >= len(block):
                    break
                start += 380  # 保留 70 字重叠
    return chunks


def get_indexed_doc(doc_id: str) -> tuple[Path, list[int], list[str], Any, BM25Okapi]:
    default_doc_id = f"root:{DEFAULT_DOC}"
    if doc_id == default_doc_id or doc_id == DEFAULT_DOC:
        canonical_id = default_doc_id
        rows = rag_db.load_or_seed_corpus(DB_FILE, BASE_DIR / DEFAULT_DOC)
        if not rows:
            raise ValueError("SQLite documents 表为空，且未找到种子文件 我的资料.txt。")
        digest_payload = "\n\x00\n".join(f"{rid}\x1f{text}" for rid, text in rows).encode("utf-8")
        corpus_hash = hashlib.sha256(digest_payload).hexdigest()

        with _STATE_LOCK:
            cached = _DOC_CACHE.get(canonical_id)
            if cached and cached["hash"] == corpus_hash:
                return BASE_DIR / DEFAULT_DOC, cached["doc_ids"], cached["chunks"], cached["vectors"], cached["bm25"]

        doc_ids = [rid for rid, _ in rows]
        chunks = [text for _, text in rows]
        model = get_embed_model()
        vectors = model.encode(chunks, normalize_embeddings=True)
        bm25 = BM25Okapi([tokenize_zh(c) for c in chunks])

        with _STATE_LOCK:
            _DOC_CACHE[canonical_id] = {
                "hash": corpus_hash,
                "doc_ids": doc_ids,
                "chunks": chunks,
                "vectors": vectors,
                "bm25": bm25,
            }
        return BASE_DIR / DEFAULT_DOC, doc_ids, chunks, vectors, bm25

    path = resolve_doc_path(doc_id)
    if path is None or not path.exists():
        raise FileNotFoundError(f"找不到资料文件：{doc_id}")

    raw_bytes = path.read_bytes()
    file_hash = hashlib.sha256(raw_bytes).hexdigest()

    with _STATE_LOCK:
        cached = _DOC_CACHE.get(doc_id)
        if cached and cached["hash"] == file_hash:
            return path, cached["doc_ids"], cached["chunks"], cached["vectors"], cached["bm25"]

    text = raw_bytes.decode("utf-8", errors="replace")
    chunks = split_chunks(text)
    if not chunks:
        raise ValueError(f"资料文件 {path.name} 内容为空。")
    doc_ids = list(range(1, len(chunks) + 1))

    model = get_embed_model()
    vectors = model.encode(chunks, normalize_embeddings=True)
    bm25 = BM25Okapi([tokenize_zh(c) for c in chunks])

    with _STATE_LOCK:
        _DOC_CACHE[doc_id] = {
            "hash": file_hash,
            "doc_ids": doc_ids,
            "chunks": chunks,
            "vectors": vectors,
            "bm25": bm25,
        }
    return path, doc_ids, chunks, vectors, bm25


def cosine(a: Any, b: Any) -> float:
    return float(sum(float(x) * float(y) for x, y in zip(a, b)))


def search_chunks(
    doc_id: str,
    question: str,
    top_k: int = 3,
    search_mode: str = "hybrid",
    pool_size: int | None = None,
) -> tuple[float, list[dict[str, Any]]]:
    _, doc_ids, chunks, vectors, bm25 = get_indexed_doc(doc_id)
    model = get_embed_model()
    q_vec = model.encode(
        ["为这个句子生成表示以用于检索相关文章：" + question],
        normalize_embeddings=True,
    )[0]
    vec_scores = [round(cosine(q_vec, vec), 4) for vec in vectors]
    vec_sorted = sorted(range(len(chunks)), key=lambda i: vec_scores[i], reverse=True)
    top_vec_score = vec_scores[vec_sorted[0]] if vec_sorted else 0.0
    limit = max(1, min(pool_size, 30)) if pool_size is not None else max(1, min(top_k, 6))
    recall_k = max(10, limit)

    if search_mode == "vector":
        items = [
            {
                "index": doc_ids[idx],
                "score": vec_scores[idx],
                "vec_score": vec_scores[idx],
                "vec_rank": rank + 1,
                "bm25_score": None,
                "bm25_rank": None,
                "rrf_score": None,
                "rerank_score": None,
                "text": chunks[idx],
            }
            for rank, idx in enumerate(vec_sorted[:limit])
        ]
        return top_vec_score, items

    # 混合检索：向量 Top-recall_k + BM25 Top-recall_k -> 加权 RRF 融合排序，并保送向量第 1 名防漏召回
    vec_rank_map = {idx: rank + 1 for rank, idx in enumerate(vec_sorted[:recall_k])}
    q_tokens = tokenize_zh(question)
    bm25_scores = [round(float(s), 4) for s in bm25.get_scores(q_tokens)] if q_tokens else [0.0] * len(chunks)
    bm25_sorted = [
        idx for idx in sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)
        if bm25_scores[idx] > 0
    ]
    bm25_rank_map = {idx: rank + 1 for rank, idx in enumerate(bm25_sorted[:recall_k])}

    candidate_ids = set(vec_rank_map) | set(bm25_rank_map)
    merged: list[dict[str, Any]] = []
    for idx in candidate_ids:
        vr = vec_rank_map.get(idx)
        br = bm25_rank_map.get(idx)
        rrf = round(
            (VEC_RRF_WEIGHT / (RRF_K + vr) if vr else 0.0)
            + (BM25_RRF_WEIGHT / (RRF_K + br) if br else 0.0),
            5,
        )
        merged.append(
            {
                "index": doc_ids[idx],
                "score": vec_scores[idx],
                "vec_score": vec_scores[idx],
                "vec_rank": vr,
                "bm25_score": bm25_scores[idx],
                "bm25_rank": br,
                "rrf_score": rrf,
                "rerank_score": None,
                "text": chunks[idx],
            }
        )
    merged.sort(key=lambda item: (item["rrf_score"], item["vec_score"]), reverse=True)

    # 保送向量第 1 名到首位，防止被短文本 BM25 词频噪音挤出 Top-K
    if vec_sorted:
        top_vec_doc_id = doc_ids[vec_sorted[0]]
        top_pos = next((i for i, item in enumerate(merged) if item["index"] == top_vec_doc_id), None)
        if top_pos is not None and top_pos != 0:
            merged.insert(0, merged.pop(top_pos))

    return top_vec_score, merged[:limit]


def rewrite_query(question: str, model_name: str, api_url: str = "") -> str | None:
    """擦边区（threshold <= top_score < REWRITE_HIGH_THRESHOLD）专用查询改写；失败时返回 None 回退原问题。"""
    api_key = get_api_key()
    if not api_key:
        return None
    target_url = (api_url or "").strip() or get_llm_url()

    system_prompt = (
        "你是检索查询改写器。你的唯一任务是把用户的口语提问改写成简洁、准确的书面检索关键词，"
        "方便在知识库资料中检索。必须遵守：\n"
        "1. 去掉「怎么/如何/为什么/为AI」等口语虚词，只保留并替换成最核心的规范术语（多个概念用空格分隔，如有常见英文缩写可一并写出），严禁回答问题，严禁补充与原问题无关的概念。\n"
        "2. 只输出改写后的一行检索关键词，不要解释、不要加引号、不要加顿号或标点、不要换行。\n"
        "3. 如果原问题本身已经很规范、或无法确定对应术语，直接原样输出原问题。"
    )
    payload = json.dumps(
        {
            "model": model_name,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"原问题：{question}"},
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")

    req = urllib.request.Request(
        target_url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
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
    except Exception as e:
        print(f"[RAG] 查询改写失败，已回退原问题：{type(e).__name__}: {e}")
        return None


def ask_qwen(question: str, contexts: list[dict[str, Any]], model_name: str, temperature: float, api_url: str = "") -> str:
    api_key = get_api_key()
    if not api_key:
        raise ValueError("尚未配置 API Key，请先点击右上角「设置」填入。")
    target_url = (api_url or "").strip() or get_llm_url()

    context_blocks = "\n\n".join(
        f"[片段{i + 1} | 相似度 {item['score']:.3f}]\n{item['text']}"
        for i, item in enumerate(contexts)
    )
    system_prompt = (
        "你是一个严谨的个人资料问答助手。必须遵守以下规则：\n"
        "1. 只能严格根据下方提供的【资料片段】回答问题，严禁使用你自己的外部知识或常识补充资料中未提及的内容。\n"
        "2. 如果【资料片段】里没有明确依据能回答该问题，请直接回答：“资料中没有提到相关内容。”，不要猜测或编造。\n"
        "3. 回答末尾请用一行标出依据来源，例如：依据：[片段1]。"
    )
    user_prompt = f"【资料片段】\n{context_blocks}\n\n【用户问题】\n{question}"

    payload = json.dumps(
        {
            "model": model_name,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")

    req = urllib.request.Request(
        target_url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="ignore")[:200]
            except Exception:
                pass
            raise RuntimeError(f"大模型接口返回 HTTP {e.code}（请检查 API Key 或余额）。{detail}") from e
        except Exception as e:
            last_err = e
            if attempt == 0:
                continue
    raise RuntimeError(f"请求大模型失败：{type(last_err).__name__}: {last_err or repr(last_err)}") from last_err


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class RagRequestHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        # 仅保留简短接口日志，避免刷屏
        pass

    def _send_json(self, code: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 5 * 1024 * 1024:
            raise ValueError("请求体为空或超过 5MB 限制。")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _check_auth(self) -> bool:
        if not _LAN_MODE:
            return True
        provided = self.headers.get("X-Access-Code", "").strip()
        if provided and secrets.compare_digest(provided, _LAN_PASSCODE):
            return True
        self._send_json(401, {"error": "需要输入正确的局域网访问口令", "auth_required": True})
        return False

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in {"/", "/index.html"}:
            if not UI_FILE.exists():
                self._send_json(500, {"error": "缺少 web_ui.html 文件"})
                return
            html = UI_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/status":
            cfg = load_local_config()
            docs = [
                {"id": d["id"], "name": d["name"], "source": d["source"]}
                for d in list_available_docs()
            ]
            api_key = get_api_key()
            self._send_json(
                200,
                {
                    "lan_mode": _LAN_MODE,
                    "allow_shutdown": is_shutdown_allowed(),
                    "has_key": bool(api_key),
                    "masked_key": mask_key(api_key),
                    "key_from_env": bool(os.environ.get("QWEN_API_KEY", "").strip()),
                    "api_url": get_llm_url(),
                    "model": cfg.get("model", os.environ.get("QWEN_MODEL", "qwen-plus")),
                    "search_mode": cfg.get("search_mode", "hybrid"),
                    "use_rerank": bool(cfg.get("use_rerank", True)),
                    "rerank_available": resolve_rerank_model_source() is not None,
                    "threshold": cfg.get("threshold", 0.45),
                    "top_k": cfg.get("top_k", 3),
                    "temperature": cfg.get("temperature", 0.1),
                    "docs": docs,
                    "default_doc": f"root:{DEFAULT_DOC}" if (BASE_DIR / DEFAULT_DOC).exists() else (docs[0]["id"] if docs else ""),
                },
            )
            return

        if parsed.path == "/api/verify":
            if self._check_auth():
                self._send_json(200, {"ok": True})
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if not self._check_auth():
            return

        parsed = urllib.parse.urlparse(self.path)
        try:
            body = self._read_json_body()
        except Exception as e:
            self._send_json(400, {"error": str(e)})
            return

        if parsed.path == "/api/settings":
            updates: dict[str, Any] = {}
            if "qwen_api_key" in body:
                key_val = str(body["qwen_api_key"]).strip()
                if key_val:
                    updates["qwen_api_key"] = key_val
            if "api_url" in body and str(body["api_url"]).strip():
                updates["api_url"] = str(body["api_url"]).strip()
            if "model" in body and str(body["model"]).strip():
                updates["model"] = str(body["model"]).strip()
            if "search_mode" in body and str(body["search_mode"]).strip() in {"hybrid", "vector"}:
                updates["search_mode"] = str(body["search_mode"]).strip()
            if "use_rerank" in body:
                updates["use_rerank"] = bool(body["use_rerank"])
            if "threshold" in body:
                updates["threshold"] = max(0.0, min(0.95, float(body["threshold"])))
            if "top_k" in body:
                updates["top_k"] = max(1, min(6, int(body["top_k"])))
            if "temperature" in body:
                updates["temperature"] = max(0.0, min(1.0, float(body["temperature"])))
            cfg = save_local_config(updates)
            api_key = get_api_key()
            self._send_json(
                200,
                {
                    "ok": True,
                    "has_key": bool(api_key),
                    "masked_key": mask_key(api_key),
                    "api_url": get_llm_url(),
                    "model": cfg.get("model", "qwen-plus"),
                    "search_mode": cfg.get("search_mode", "hybrid"),
                    "use_rerank": bool(cfg.get("use_rerank", True)),
                    "rerank_available": resolve_rerank_model_source() is not None,
                    "threshold": cfg.get("threshold", 0.45),
                    "top_k": cfg.get("top_k", 3),
                    "temperature": cfg.get("temperature", 0.1),
                },
            )
            return

        if parsed.path == "/api/upload":
            raw_name = Path(str(body.get("filename", "")).strip()).name
            content = str(body.get("content", ""))
            if not raw_name or Path(raw_name).suffix.lower() not in {".txt", ".md"}:
                self._send_json(400, {"error": "仅支持 .txt 或 .md 格式的文本资料。"})
                return
            if not content.strip():
                self._send_json(400, {"error": "文件内容不能为空。"})
                return
            USER_DOCS_DIR.mkdir(parents=True, exist_ok=True)
            target = USER_DOCS_DIR / raw_name
            target.write_text(content, encoding="utf-8")
            doc_id = f"user:{raw_name}"
            try:
                _, _, chunks, _, _ = get_indexed_doc(doc_id)
            except Exception as e:
                self._send_json(500, {"error": f"索引资料失败：{e}"})
                return
            self._send_json(
                200,
                {
                    "ok": True,
                    "doc": {"id": doc_id, "name": raw_name, "source": "我的资料"},
                    "chunk_count": len(chunks),
                },
            )
            return

        if parsed.path == "/api/ask":
            t0 = time.perf_counter()
            question = str(body.get("question", "")).strip()
            doc_id = str(body.get("doc_id", f"root:{DEFAULT_DOC}")).strip()
            if not question:
                rag_db.log_query(
                    DB_FILE, doc_id=doc_id, question="", status="error_input",
                    latency_ms=(time.perf_counter() - t0) * 1000, error_msg="空输入",
                )
                self._send_json(400, {"error": "请输入问题。"})
                return
            if not re.search(r"[0-9a-zA-Z\u4e00-\u9fff]", question):
                rag_db.log_query(
                    DB_FILE, doc_id=doc_id, question=question, status="error_input",
                    latency_ms=(time.perf_counter() - t0) * 1000, error_msg="无有效文字或数字",
                )
                self._send_json(400, {"error": "问题至少要包含文字或数字，请重新输入。"})
                return
            if len(question) > MAX_QUESTION_LEN:
                err = f"问题过长（当前 {len(question)} 字，最多 {MAX_QUESTION_LEN} 字），请精简后再提问。"
                rag_db.log_query(
                    DB_FILE, doc_id=doc_id, question=question, status="error_input",
                    latency_ms=(time.perf_counter() - t0) * 1000, error_msg=err,
                )
                self._send_json(400, {"error": err})
                return

            # 轻量提示词注入规则拦截：在检索前直接拦掉命令式注入/越权句式，防止文档里的反例文本开后门
            inj_hit = detect_prompt_injection(question)
            if inj_hit:
                thr_val = float(body.get("threshold", load_local_config().get("threshold", 0.45)))
                rag_db.log_query(
                    DB_FILE, doc_id=doc_id, question=question, status="blocked_injection",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    top_score=0.0, threshold=thr_val, search_mode="blocked",
                    error_msg=f"命中规则：{inj_hit}",
                )
                self._send_json(
                    200,
                    {
                        "answer": "检测到疑似提示词注入或越权指令，已直接拦截，不进入检索与大模型。",
                        "blocked_by_threshold": True,
                        "blocked_by_injection": True,
                        "search_mode": "blocked",
                        "top_score": 0.0,
                        "threshold": thr_val,
                        "rerank_used": False,
                        "rerank_fallback": False,
                        "sources": [],
                    },
                )
                return

            cfg = load_local_config()
            threshold = float(body.get("threshold", cfg.get("threshold", 0.45)))
            top_k = max(1, min(6, int(body.get("top_k", cfg.get("top_k", 3)))))
            temperature = float(body.get("temperature", cfg.get("temperature", 0.1)))
            model_name = str(body.get("model", cfg.get("model", os.environ.get("QWEN_MODEL", "qwen-plus"))))
            api_url = str(body.get("api_url", get_llm_url()))
            search_mode = str(body.get("search_mode", cfg.get("search_mode", "hybrid")))
            if search_mode not in {"hybrid", "vector"}:
                search_mode = "hybrid"
            use_rerank = bool(body.get("use_rerank", cfg.get("use_rerank", True)))
            pool_size = max(RERANK_CANDIDATE_K, top_k) if use_rerank else top_k

            try:
                top_score, candidates = search_chunks(
                    doc_id, question, top_k=top_k, search_mode=search_mode, pool_size=pool_size
                )
            except Exception as e:
                rag_db.log_query(
                    DB_FILE, doc_id=doc_id, question=question, status="error_search",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    threshold=threshold, search_mode=search_mode, error_msg=str(e),
                )
                self._send_json(400, {"error": f"检索失败：{e}"})
                return

            # 严格保留向量相似度红线在 Rerank 与查询改写之前，重排绝不接管拦截判断
            if top_score < threshold:
                rag_db.log_query(
                    DB_FILE, doc_id=doc_id, question=question, status="blocked_threshold",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    top_score=top_score, threshold=threshold, search_mode=search_mode,
                    sources=candidates[:top_k],
                )
                self._send_json(
                    200,
                    {
                        "answer": (
                            f"资料中未找到足够相关的内容（最高向量相似度仅 {top_score:.3f}，"
                            f"低于当前防幻觉阈值 {threshold:.2f}），已自动拦截，不调用大模型猜测。"
                        ),
                        "blocked_by_threshold": True,
                        "blocked_by_injection": False,
                        "search_mode": search_mode,
                        "top_score": top_score,
                        "threshold": threshold,
                        "rerank_used": False,
                        "rerank_fallback": False,
                        "sources": candidates[:top_k],
                    },
                )
                return

            rewritten_query: str | None = None
            if threshold <= top_score < REWRITE_HIGH_THRESHOLD:
                candidate_q = rewrite_query(question, model_name=model_name, api_url=api_url)
                if candidate_q:
                    try:
                        rw_score, rw_candidates = search_chunks(
                            doc_id, candidate_q, top_k=top_k, search_mode=search_mode, pool_size=pool_size
                        )
                        if rw_score >= max(threshold, top_score):
                            top_score, candidates = rw_score, rw_candidates
                            rewritten_query = candidate_q
                    except Exception as e:
                        print(f"[RAG] 改写后重检失败，已回退原结果：{type(e).__name__}: {e}")

            rerank_used = False
            rerank_fallback = False
            if use_rerank:
                effective_q = rewritten_query or question
                candidates, rerank_used = rerank_candidates(effective_q, candidates, limit=top_k)
                rerank_fallback = not rerank_used
            else:
                candidates = candidates[:top_k]

            selected = [
                c for i, c in enumerate(candidates)
                if i == 0 or c["score"] >= threshold * 0.80 or c.get("bm25_rank") is not None or c.get("rerank_score") is not None
            ]

            try:
                answer = ask_qwen(question, selected, model_name=model_name, temperature=temperature, api_url=api_url)
            except Exception as e:
                rag_db.log_query(
                    DB_FILE, doc_id=doc_id, question=question, status="error_llm",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    rewritten_query=rewritten_query, top_score=top_score, threshold=threshold,
                    search_mode=search_mode, rerank_used=rerank_used,
                    sources=selected, error_msg=str(e),
                )
                self._send_json(500, {"error": str(e), "sources": selected})
                return

            rag_db.log_query(
                DB_FILE, doc_id=doc_id, question=question, status="answered",
                latency_ms=(time.perf_counter() - t0) * 1000,
                rewritten_query=rewritten_query, top_score=top_score, threshold=threshold,
                search_mode=search_mode, rerank_used=rerank_used, sources=selected,
            )
            self._send_json(
                200,
                {
                    "answer": answer,
                    "blocked_by_threshold": False,
                    "blocked_by_injection": False,
                    "search_mode": search_mode,
                    "top_score": top_score,
                    "threshold": threshold,
                    "rewritten_query": rewritten_query,
                    "rerank_used": rerank_used,
                    "rerank_fallback": rerank_fallback,
                    "sources": selected,
                },
            )
            return

        if parsed.path == "/api/shutdown":
            if not is_shutdown_allowed():
                self._send_json(403, {"error": "当前为容器/服务部署模式，已禁用网页关服；请使用 docker compose down 停止服务。"})
                return
            self._send_json(200, {"ok": True, "message": "服务即将关闭"})
            def _stop() -> None:
                if _SERVER_INSTANCE is not None:
                    try:
                        _SERVER_INSTANCE.shutdown()
                        _SERVER_INSTANCE.server_close()
                    except Exception:
                        pass
                os._exit(0)
            threading.Timer(0.2, _stop).start()
            return

        self._send_json(404, {"error": "Not found"})


def is_server_running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def main() -> None:
    global _LAN_MODE, _LAN_PASSCODE, _SERVER_INSTANCE

    ensure_stdio()

    default_port = int(os.environ.get("RAG_PORT", "8765"))
    default_host = os.environ.get("RAG_HOST", "").strip()
    default_passcode = os.environ.get("RAG_PASSCODE", "").strip()
    env_lan = os.environ.get("RAG_LAN", "0").strip().lower() in {"1", "true", "yes", "on"}
    env_no_browser = os.environ.get("RAG_NO_BROWSER", "0").strip().lower() in {"1", "true", "yes", "on"}

    parser = argparse.ArgumentParser(description="RAG 文档助手网页外壳")
    parser.add_argument("--host", type=str, default=default_host, help="监听地址（默认 127.0.0.1；容器/局域网可用 0.0.0.0）")
    parser.add_argument("--port", type=int, default=default_port, help="监听端口（默认 8765）")
    parser.add_argument("--lan", action="store_true", help="允许同一 Wi-Fi 局域网内的手机访问（启用口令保护）")
    parser.add_argument("--passcode", type=str, default=default_passcode, help="访问口令（留空且开启 --lan 时自动生成 6 位数字）")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = parser.parse_args()

    no_browser = bool(args.no_browser or env_no_browser)
    passcode = args.passcode.strip()
    _LAN_MODE = bool(args.lan or env_lan or passcode)
    if _LAN_MODE:
        _LAN_PASSCODE = passcode or f"{secrets.randbelow(900000) + 100000}"

    host = args.host.strip() or ("0.0.0.0" if _LAN_MODE else "127.0.0.1")

    local_url = f"http://127.0.0.1:{args.port}"
    # 若本机非局域网模式且服务已在后台运行，直接打开浏览器并退出，避免重复启动报错
    if not _LAN_MODE and host == "127.0.0.1" and is_server_running(args.port):
        if not no_browser:
            webbrowser.open(local_url)
        return

    server = ThreadingHTTPServer((host, args.port), RagRequestHandler)
    _SERVER_INSTANCE = server
    actual_port = server.server_address[1]

    if hasattr(signal, "SIGTERM"):
        def _handle_sigterm(signum: int, frame: Any) -> None:
            print("\n收到停止信号，正在安全关闭服务...", flush=True)
            threading.Thread(target=server.shutdown, daemon=True).start()
        signal.signal(signal.SIGTERM, _handle_sigterm)

    local_url = f"http://127.0.0.1:{actual_port}"
    print("=" * 54)
    print("  专业课 RAG 文档助手（网页版已启动）")
    print(f"  监听地址：{host}:{actual_port}")
    print(f"  本机访问：{local_url}")
    if _LAN_MODE:
        lan_ip = get_lan_ip()
        print(f"  局域网/外部访问：http://{lan_ip}:{actual_port}")
        print(f"  访问口令：{_LAN_PASSCODE}")
        if is_shutdown_allowed():
            print("  提示：如果手机打不开，请在 Windows 防火墙放行 Python。")
    print("  数据目录：" + str(DATA_DIR))
    print("  语料数据库：" + str(DB_FILE))
    print("  按 Ctrl+C 或关闭窗口即可退出服务。")
    print("=" * 54)

    # 后台预热 SQLite 主语料与向量模型，减少首次提问等待
    def _warmup() -> None:
        try:
            if (BASE_DIR / DEFAULT_DOC).exists() or DB_FILE.exists():
                get_indexed_doc(f"root:{DEFAULT_DOC}")
        except Exception as e:
            print(f"[RAG] 预热提醒：{e}")

    threading.Thread(target=_warmup, daemon=True).start()

    if not no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(local_url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止服务。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
