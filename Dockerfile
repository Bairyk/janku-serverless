FROM runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04

WORKDIR /app

# Install dependencies
RUN pip install --no-cache-dir \
    runpod>=1.6.0 \
    diffusers>=0.24.0 \
    transformers>=4.35.0 \
    accelerate>=0.24.0 \
    torch>=2.0.0 \
    torchvision>=0.15.0 \
    Pillow>=10.0.0 \
    safetensors>=0.4.0 \
    xformers>=0.0.22 \
    huggingface_hub>=0.19.0

# Copy handler
COPY rp_handler.py .

# Set environment
ENV PYTHONUNBUFFERED=1

# Start handler
CMD ["python", "rp_handler.py"]
