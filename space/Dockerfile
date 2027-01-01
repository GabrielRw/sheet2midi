FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    poppler-utils \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY pyproject.toml README.md LICENSE /app/
COPY src /app/src
COPY app.py /app/app.py
RUN pip install --no-cache-dir --no-deps .

# Bake homr CPU ONNX models into the image so USER user never downloads at runtime
RUN homr --init --no-title && \
    chown -R user:user /app /home/user /usr/local/lib/python3.11/site-packages/homr

USER user
EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
