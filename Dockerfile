# Base image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies & python-multipart
RUN apt-get update && apt-get install -y git \
    && pip install --no-cache-dir python-multipart \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements & install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Optional: gunakan user non-root
RUN useradd -m appuser
USER appuser

# Expose port
EXPOSE 8000

# Jalankan FastAPI
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
