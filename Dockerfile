FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    SCI_MODE=auto \
    SCI_HOST=0.0.0.0 \
    SCI_PORT=7860

COPY requirements.txt ./
RUN pip install --no-cache-dir --timeout 120 -r requirements.txt \
    -i https://mirrors.aliyun.com/pypi/simple/ \
    --trusted-host mirrors.aliyun.com

COPY . .

# Allow runtime writes to data/user_library.json even under non-root container UIDs
RUN chmod -R a+rwX /app/data

EXPOSE 7860

CMD ["python", "scripts/web_server.py"]
