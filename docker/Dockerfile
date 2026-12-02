FROM intel/dlstreamer:latest

USER root

RUN python3 -m pip install --no-cache-dir --break-system-packages --upgrade-strategy only-if-needed \
    fastapi "uvicorn[standard]" python-multipart pyyaml && \
    (python3 -c "import cv2" 2>/dev/null || python3 -m pip install --no-cache-dir --break-system-packages --upgrade-strategy only-if-needed opencv-python-headless)

ENV PYTHONPATH=/workspace:/opt/intel/dlstreamer/gstreamer/lib/python3/dist-packages:/opt/intel/dlstreamer/python
ENV PYTHONUNBUFFERED=1

WORKDIR /workspace
EXPOSE 8000

CMD ["python3", "-m", "src.main"]
