FROM python:3.13-slim
WORKDIR /srv/rag
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TIKTOKEN_CACHE_DIR=/opt/tokenizers
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && python -c 'import tiktoken; tiktoken.get_encoding("cl100k_base")' && chmod -R a+rX /opt/tokenizers
COPY app app
USER 65534:65534
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
