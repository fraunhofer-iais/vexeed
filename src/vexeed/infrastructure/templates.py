"""
This module provides templates to generate various configuration files.
"""

DOCKERFILE = """\
FROM {base_image}
ARG uid
ARG gid
# Set per machine by vexeed.infrastructure.torch_index.torch_build_args(): the same
# torch version and wheel index as the app environment.
ARG torch_index_url=https://download.pytorch.org/whl/cpu
ARG torch_version=

ENV HF_HOME=/cache/huggingface/hub

RUN set -xEeu && \\
    export USERS_GID=${{gid}} && \\
    export DEBIAN_FRONTEND="noninteractive" && \\
    apt-get update && \\
    apt-get install -y tini g++ && \\
    adduser \\
        --disabled-password \\
        --gecos "" \\
        --home /{user} \\
        --uid ${{uid}} \\
        {user} && \\
    apt-get clean && \\
    rm -rf /var/lib/apt/lists/* && \\
    pip install debugpy && \\
    mkdir -p /cache && \\
    chown -R {user}: /cache

{python_reqs}
RUN pip uninstall -y torch torchvision || true && \\
    pip install --no-cache-dir --index-url ${{torch_index_url}} \\
        "torch${{torch_version:+==${{torch_version}}}}" torchvision

EXPOSE 6000
EXPOSE 5678

WORKDIR /{user}
USER {user}
RUN mkdir -p ${{HF_HOME}}
ENTRYPOINT ["/usr/bin/tini", "--"]
"""

ML_MODEL = """\
flavors:
  python_function:
    docker_user: {docker_user}
    loader_module: model
    main: model_under_test
"""
