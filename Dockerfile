FROM runpod/pytorch:2.1.0-py3.10-cuda12.1.0-devel

WORKDIR /app

# Install dependencies
RUN pip install --no-cache-dir runpod diffusers accelerate transformers safetensors xformers

# Copy model file (6.9GB) into the image
COPY cyberrealisticPony_v130.safetensors /app/cyberrealisticPony_v130.safetensors

# Copy handler
COPY handler.py /app/handler.py

CMD ["python", "-u", "handler.py"]
