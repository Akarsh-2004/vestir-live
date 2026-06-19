# Vestir API — production image for Render (FastAPI + ML pipeline)
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/var/data \
    HUMAN_PARSER_PRIMARY=fashn \
    FASHN_GEMINI_PARSE=1 \
    FASHN_PARSE_VIA_API=1 \
    GEMINI_SEGMENTER_ONLY=0 \
    ADDON_GEMINI_PARSE_ONLY=0 \
    ADDON_SEGFORMER_CROP_PASS=0 \
    YOLO_MODEL_PATH=/app/yolo11s-seg.pt \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

WORKDIR /app

# OpenCV + common ML runtime libs (headless)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pipeline_next/requirements.txt /app/pipeline_next/requirements.txt
# CPU-only PyTorch — Render has no GPU; avoids pip backtracking through CUDA wheels (~2GB).
RUN pip install --upgrade "pip<25" "setuptools>=70.0.0,<82" wheel && \
    pip install "numpy>=1.24.0,<2.0.0" && \
    pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r /app/pipeline_next/requirements.txt

COPY pipeline_next /app/pipeline_next

# Bake SegFormer-B2 clothing parser (addon dual-parse stack with SCHP).
ENV HF_HOME=/app/data/models/hf \
    TRANSFORMERS_CACHE=/app/data/models/hf
RUN mkdir -p /app/data/models/segformer /app/data/models/fashn-human-parser /var/data/data/storage /var/data/data/vector && \
    python -c "from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor; \
mid='mattmdjaga/segformer_b2_clothes'; \
SegformerImageProcessor.from_pretrained(mid, cache_dir='/app/data/models/segformer'); \
SegformerForSemanticSegmentation.from_pretrained(mid, cache_dir='/app/data/models/segformer')" && \
    python -c "from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor; \
mid='fashn-ai/fashn-human-parser'; \
SegformerImageProcessor.from_pretrained(mid, cache_dir='/app/data/models/fashn-human-parser'); \
SegformerForSemanticSegmentation.from_pretrained(mid, cache_dir='/app/data/models/fashn-human-parser')" && \
    python -c "from ultralytics import YOLO; YOLO('yolo11s-seg.pt')"

EXPOSE 10000

# Render sets PORT; default 10000 for local docker run
CMD uvicorn pipeline_next.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1
