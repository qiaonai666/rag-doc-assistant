# syntax=docker/dockerfile:1
FROM python:3.12-slim

# 构建参数（均可在 docker compose build 或 .env 中覆盖）
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG HF_ENDPOINT=https://hf-mirror.com
# 设为 1 可在构建阶段将模型直接打进镜像（离线秒开，但镜像体积会增大）
ARG PRELOAD_EMBED_MODEL=0
ARG PRELOAD_RERANK_MODEL=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    HF_HOME=/app/models/huggingface \
    MODELSCOPE_CACHE=/app/models/modelscope \
    HF_ENDPOINT=${HF_ENDPOINT} \
    RAG_DATA_DIR=/app/data \
    RAG_HOST=0.0.0.0 \
    RAG_PORT=8765 \
    RAG_NO_BROWSER=1 \
    RAG_DISABLE_SHUTDOWN=1

WORKDIR /app

# 1. 先安装依赖（利用层缓存：只改业务代码时无需重装依赖）
#    先装 CPU 版 torch，再装 sentence-transformers，可省下约 3GB 的 CUDA 体积
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url "${TORCH_INDEX_URL}" torch \
 && pip install --no-cache-dir --index-url "${PIP_INDEX_URL}" -r requirements.txt

# 2. 创建数据持久化目录与模型缓存目录
RUN mkdir -p /app/data/user_docs /app/models/huggingface /app/models/modelscope

# 3. 可选：构建时预下载模型进镜像（默认关闭，改由运行时卷持久化，保持镜像小巧）
RUN if [ "${PRELOAD_EMBED_MODEL}" = "1" ]; then \
      python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-zh-v1.5')"; \
    fi \
 && if [ "${PRELOAD_RERANK_MODEL}" = "1" ]; then \
      python -c "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-base')"; \
    fi

# 4. 仅显式复制运行所需代码与默认知识库（双重防护，绝不打包 local_config.json/.env）
ENV RAG_DB_PATH=/app/data/rag.db
COPY web_app.py web_ui.html rag.py rag_db.py corpus_cli.py 我的资料.txt ./

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/status', timeout=3)" || exit 1

CMD ["python", "web_app.py"]
