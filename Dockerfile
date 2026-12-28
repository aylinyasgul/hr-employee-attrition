# Self-contained API image: trains the model from the committed data, then serves it.
# Used by Render. Build from the repo root: docker build -t attrition-api .
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY 06-cicd/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY 06-cicd/train.py 06-cicd/app.py ./
COPY data/processed/ data/processed/
RUN DATA_DIR=data/processed python train.py

ENV PORT=9696
EXPOSE 9696

CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
