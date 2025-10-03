FROM runpod/pytorch:2.2.0-py3.10-cuda12.1.1-devel-ubuntu22.04

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the handler script
COPY rp_handler.py .

# Create models directory
RUN mkdir -p /app/models

# Download the model from URL (you'll need to host it somewhere accessible)
# Or you can bake it into the image if you build locally
# For now, the model will be downloaded on first run or you can add it to the image

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=/app/models/JANKUV5TrainedNoobai_v50.safetensors

# Start the handler
CMD ["python", "-u", "rp_handler.py"]
