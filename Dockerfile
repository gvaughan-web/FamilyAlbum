# Family Archive in a container: Python, OpenCV, the face models' runtime, ffmpeg and exiftool.
FROM python:3.12-slim-bookworm

LABEL org.opencontainers.image.source="https://github.com/gvaughan-web/FamilyAlbum" \
      org.opencontainers.image.description="Family Album: non-destructive clean-up of scanned family photos" \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libimage-exiftool-perl tesseract-ocr libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .

# /scans    your scans, mounted read-only
# /project  recipes, decisions, the finished library and videos
# /models   face models, downloaded once and kept between runs
ENV UNIFACE_CACHE_DIR=/models \
    FARCHIVE_AUTO_INIT_SOURCE=/scans \
    FARCHIVE_HOST=0.0.0.0 \
    PYTHONUNBUFFERED=1

WORKDIR /project
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/job', timeout=4)" || exit 1

# The container is the web app: open http://localhost:8765
ENTRYPOINT ["farchive"]
CMD ["serve", "--no-browser"]
