# 文档助手（GitHub 安全版）
# key 不写进代码：运行前在 PowerShell 里设置环境变量（不要截图发给任何人）
#   $env:QWEN_API_KEY = "你的千问key"
#   python rag.py
# 第一次运行会下载中文向量模型 BAAI/bge-small-zh-v1.5（约 96MB）。

import json
import os
import urllib.error
import urllib.request

API_KEY = os.environ.get("QWEN_API_KEY", "").strip()
if not API_KEY:
    raise SystemExit(
        "还没设置 key。先在 PowerShell 输：$env:QWEN_API_KEY = \"你的千问key\"，再运行 python rag.py"
    )

LLM_MODEL = os.environ.get("QWEN_MODEL", "qwen-plus")
LLM_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

with open("我的资料.txt", encoding="utf-8") as f:
    text = f.read()
chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
print(f"资料切成了 {len(chunks)} 块")

print("正在加载向量模型（第一次运行要下载约 96MB，耐心等，别关窗口）...")
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
chunk_vectors = model.encode(chunks, normalize_embeddings=True)
print(f"模型加载好了，每块资料变成了一串 {len(chunk_vectors[0])} 个数字的向量")


def cosine(a, b):
    return float(sum(float(x) * float(y) for x, y in zip(a, b)))


def vector_ranking(question):
    q_vec = model.encode(
        ["为这个句子生成表示以用于检索相关文章：" + question],
        normalize_embeddings=True,
    )[0]
    scored = [(cosine(q_vec, v), c) for v, c in zip(chunk_vectors, chunks)]
    return sorted(scored, key=lambda x: x[0], reverse=True)


def ask_llm(question, context):
    prompt = f"根据下面资料回答问题，资料里没有就说不知道。\n\n资料：{context}\n\n问题：{question}"
    data = json.dumps(
        {"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}]}
    ).encode()
    req = urllib.request.Request(
        LLM_URL,
        data=data,
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"接口返回 {e.code}：多半是 key 或余额的问题。")
    return result["choices"][0]["message"]["content"]


if __name__ == "__main__":
    while True:
        q = input("问一个资料里的问题（直接回车退出）：").strip()
        if not q:
            break
        ranking = vector_ranking(q)
        print("向量相似度排名（越接近 1 越像）：")
        for s, c in ranking:
            print(f"  {s:.3f}  {c[:28]}...")
        print("AI 回答：", ask_llm(q, ranking[0][1]))
        print("-" * 30)
