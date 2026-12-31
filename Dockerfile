FROM python:3.12-slim AS trainer
WORKDIR /project
ENV OPENBLAS_NUM_THREADS=1
COPY requirements*.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY dataset.zip .
COPY src/ src/
RUN python -m src.train

FROM python:3.12-slim
WORKDIR /project
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
COPY requirements-runtime.txt .
RUN python -m pip install --no-cache-dir -r requirements-runtime.txt
COPY src/api.py src/inference.py src/demo.html src/
COPY --from=trainer /project/artifacts/linear.json artifacts/linear.json
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=5s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]
CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
