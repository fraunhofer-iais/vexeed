# Build the upstream MinIO community edition from its source repository.
FROM golang:1.24-bookworm AS builder

ARG MINIO_VERSION=RELEASE.2025-09-07T16-13-09Z
ARG MC_VERSION=RELEASE.2025-08-13T08-35-41Z

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch "${MINIO_VERSION}" \
    https://github.com/minio/minio.git /src/minio

RUN mkdir -p /out \
    && cd /src/minio \
    && go build -trimpath -o /out/minio .

# mc is needed only by fuzz-minio-init. Pin it too; using @latest made this
# otherwise reproducible MinIO build depend on an unrelated moving release.
RUN go install -trimpath github.com/minio/mc@"${MC_VERSION}"

FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /data

COPY --from=builder /out/minio /usr/local/bin/minio
COPY --from=builder /go/bin/mc /usr/local/bin/mc

VOLUME ["/data"]
ENTRYPOINT ["minio"]
CMD ["server", "/data"]
