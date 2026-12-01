FROM intel/dlstreamer:latest

USER root

RUN pip install --no-cache-dir \
    --break-system-packages \
    ultralytics \
    rfdetr \
    scipy \
    fastapi \
    uvicorn

WORKDIR /workspace