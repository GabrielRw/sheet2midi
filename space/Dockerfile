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

# Best effort weight warm up so first user request avoids downloading ONNX files at runtime
RUN python -c "import homr; print('homr imported:', getattr(homr, '__file__', 'ok'))" && \
    chown -R user:user /app /home/user

USER user
EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
