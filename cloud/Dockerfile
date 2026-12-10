# BEARHUSS training image. Build context = an unpacked bundle (cloud/make_bundle.sh):
#   docker build -f bearhuss_bundle/repo/cloud/Dockerfile --build-arg FLAVOR=cu12 -t bearhuss:cu12 bearhuss_bundle
#
# Plain ubuntu base, not nvidia/cuda: torch and warp wheels carry their own CUDA runtime,
# and the driver (libcuda, libEGL_nvidia) is injected by the NVIDIA Container Toolkit at
# `docker run --gpus all`. So one image works on any host driver that its FLAVOR supports:
#   cu12 -> driver >= 525 (T4, A10G, L4, A100, H100, V100?, Blackwell)   <- default, universal
#   cu13 -> driver >= 580 and sm >= 7.5 (bit-identical to the training laptop)
FROM ubuntu:24.04
ARG FLAVOR=cu12
ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    MUJOCO_GL=egl \
    BH_PREFIX=/opt/bearhuss
COPY . /tmp/bundle
RUN bash /tmp/bundle/repo/cloud/bootstrap.sh --prefix /opt/bearhuss --flavor ${FLAVOR} --no-smoke \
 && rm -rf /tmp/bundle /opt/bearhuss/.uv-cache /root/.cache \
 && chmod -R a+rwX /opt/bearhuss/playground/.local \
 && git config --system --add safe.directory "*" \
 && apt-get clean && rm -rf /var/lib/apt/lists/*
ENV MJP_DIR=/opt/bearhuss/playground \
    PY=/opt/bearhuss/playground/.venv/bin/python \
    PATH=/opt/bearhuss/bin:$PATH
WORKDIR /opt/bearhuss
# Runs/checkpoints written here; mount a host dir on it so they survive the container.
VOLUME ["/opt/bearhuss/repo/runs"]
ENTRYPOINT ["bh"]
CMD ["help"]
