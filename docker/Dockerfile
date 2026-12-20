# docker build -f docker/Dockerfile -t lineguard .
# docker run -p 8000:8000 --env-file .env lineguard

FROM python:3.11-slim AS builder
WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install ".[api]"

FROM python:3.11-slim
RUN useradd --create-home app
WORKDIR /app
COPY --from=builder /install /usr/local
COPY configs ./configs
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "lineguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
