# Stage 1: Install Python dependencies
FROM python:3.12-slim-bookworm AS builder

WORKDIR /build
COPY requirements-container.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-container.txt

# Stage 2: Minimal runtime image
FROM python:3.12-slim-bookworm

# libgomp1 needed by open3d-cpu and scipy for OpenMP
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

WORKDIR /app
COPY mesh_pipeline.py server.py ./

ENV PYTHONUNBUFFERED=1
EXPOSE 8080

CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--timeout", "600", "server:app"]
