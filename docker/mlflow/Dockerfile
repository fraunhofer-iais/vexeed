FROM python:3.10-slim-trixie

ARG MLFLOW_VERSION
ARG UID

RUN set -xEeu && \
    export DEBIAN_FRONTEND="noninteractive" && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        tini curl ca-certificates \
    && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir \
        mlflow==${MLFLOW_VERSION} \
        psycopg2-binary \
        boto3 \
    && \
    adduser \
        --uid ${UID} \
        --gecos "" \
        --home /mlflow \
        --disabled-password \
        mlflow

WORKDIR /mlflow
USER mlflow

ENTRYPOINT ["/usr/bin/tini", "--"]
