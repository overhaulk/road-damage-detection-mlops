FROM python:3.12-slim-bookworm
ARG INSTALL_MODEL=1
WORKDIR /app
ENV YOLO_CONFIG_DIR=/tmp/ultralytics
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]" \
    && if [ "$INSTALL_MODEL" = "1" ]; then \
        apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
        && rm -rf /var/lib/apt/lists/* \
        && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1 \
        && pip install --no-cache-dir ".[model]"; fi
USER 10001
EXPOSE 8000
CMD ["uvicorn", "road_damage.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
