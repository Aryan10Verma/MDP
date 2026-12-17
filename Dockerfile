# PDE LAB — Streamlit app + deal.II solver executables in one image.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PDELAB_RUNS_DIR=/data/runs \
    OMP_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        libdeal.ii-dev cmake g++ make \
        python3 python3-venv python3-dev \
        libgl1 libxrender1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN python3 -m venv /opt/venv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Build every solver that has sources (laplace, heat; navier_stokes once added)
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"$(nproc)"

RUN mkdir -p /data/runs && useradd --create-home pdelab && chown -R pdelab /data /app
USER pdelab
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
