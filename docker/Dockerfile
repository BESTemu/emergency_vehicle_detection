FROM intel/dlstreamer:latest

USER root

RUN pip install --no-cache-dir \
    ultralytics \
    rfdetr \
    scipy \
    fastapi \
    uvicorn

WORKDIR /workspace