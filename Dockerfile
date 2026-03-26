FROM public.ecr.aws/docker/library/python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libreoffice \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY src/ src/

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -e ".[simple,paddle,docling,pg,dev,vlm,auto-vlm]"


RUN mkdir -p /app/rag_storage /app/uploads /app/parser_output

ENV PYTHONPATH=/app/src

EXPOSE 8000

CMD ["uvicorn", "inforag.main:app", "--host", "0.0.0.0", "--port", "8000"]