FROM intel/dlstreamer:latest

USER root

RUN pip install --no-cache-dir \
    --break-system-packages \
    ultralytics \
    rfdetr \
    scipy \
    pyyaml \
    fastapi \
    uvicorn[standard]

ENV PYTHONPATH=/workspace

WORKDIR /workspace