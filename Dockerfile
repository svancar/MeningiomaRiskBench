# Reproducible Linux container for MeningiomaRiskBench v1.0.0
# Note: Debian Bookworm ships Base R 4.2.x via apt; verify_r.R uses pure Base R >= 4.2 with zero external CRAN/Bioconductor packages
# (native host validation was additionally verified on Base R 4.6.2).
FROM python:3.12.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        r-base-core \
        libfreetype6-dev \
        libpng-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-lock.txt /app/
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY . /app/
RUN pip install --no-cache-dir setuptools \
    && pip install --no-cache-dir --no-deps --no-build-isolation . \
    && chmod +x /app/run_all.sh

CMD ["./run_all.sh"]
