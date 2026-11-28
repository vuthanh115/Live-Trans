FROM python:3.12-slim

WORKDIR /app

COPY saydi-clone/requirements-cloud.txt ./requirements-cloud.txt
RUN pip install --no-cache-dir -r requirements-cloud.txt

COPY saydi-clone/ ./saydi-clone/

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn main:app --app-dir saydi-clone --host 0.0.0.0 --port ${PORT:-8000}"]
