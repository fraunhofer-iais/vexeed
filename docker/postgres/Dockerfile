ARG POSTGRES_TAG
FROM postgres:${POSTGRES_TAG}

ARG POSTGRES_UID

RUN set -xEeu && \
    sed -i -r "s/^(postgres:[^:]?):[0-9]+:/\1:${POSTGRES_UID}:/" /etc/passwd && \
    chown -R postgres /var/lib/postgresql
