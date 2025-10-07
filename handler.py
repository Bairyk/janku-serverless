import runpod
import torch
from diffusers import StableDiffusionXLPipeline
import base64
from io import BytesIO
import os
import sys
import logging

# Configure detailed logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Model path baked into the image
MODEL_PATH = "/app/cyberrealisticPony_v130.safetensors"

logger.info("="*60)
logger.info("STARTING RUNPOD SERVERLESS HANDLER")
logger.info("="*60)

# Check CUDA availability
logger.info(f"PyTorch version: {torch.__version__}")
logger.info(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    logger.info(f"CUDA device count: {torch.cuda.device_count()}")
    logger.info(f"CUDA device name: {torch.cuda.get_device_name(0)}")
    logger.info(f"CUDA memory allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
else:
    logger.error("CUDA is NOT available - this will fail!")

# Check model file
logger.info(f"Checking model file: {MODEL_PATH}")
if os.path.exists(MODEL_PATH):
    file_size_gb = os.path.getsize(MODEL_PATH) / (1024**3)
    logger.info(f"Model file found! Size: {file_size_gb:.2f} GB")
else:
    logger.error(f"Model file NOT found at {MODEL_PATH}")
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

logger.info("Loading SDXL model from safetensors...")
try:
    pipe = StableDiffusionXLPipeline.from_single_file(
        MODEL_PATH,
        torch_dtype=torch.float16,
        use_safetensors=True
    )
    logger.info("Model loaded into memory, moving to CUDA...")
    pipe.to("cuda")
    logger.info("Model moved to CUDA, enabling attention slicing...")
    pipe.enable_attention_slicing()
    logger.info(f"CUDA memory allocated after loading: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
    logger.info("Model loaded successfully and ready for inference!")
except Exception as e:
    logger.error(f"Failed to load model: {str(e)}", exc_info=True)
    raise

def handler(event):
    """
    Handler for RunPod serverless endpoint.
    Expected input format:
    {
        "prompt": "your prompt here",
        "negative_prompt": "optional negative prompt",
        "num_inference_steps": 30,
        "guidance_scale": 7.5,
        "width": 1024,
        "height": 1024,
        "seed": -1
    }
    """
    logger.info("="*60)
    logger.info("NEW REQUEST RECEIVED")
    try:
        input_data = event.get("input", {})
        logger.info(f"Raw event data: {event}")
        logger.info(f"Input data extracted: {input_data}")

        # Extract parameters
        prompt = input_data.get("prompt", "a beautiful landscape")
        negative_prompt = input_data.get("negative_prompt", "")
        num_inference_steps = input_data.get("num_inference_steps", 30)
        guidance_scale = input_data.get("guidance_scale", 7.5)
        width = input_data.get("width", 1024)
        height = input_data.get("height", 1024)
        seed = input_data.get("seed", -1)

        logger.info(f"Generation parameters:")
        logger.info(f"  Prompt: {prompt[:100]}{'...' if len(prompt) > 100 else ''}")
        logger.info(f"  Negative prompt: {negative_prompt[:100] if negative_prompt else 'None'}")
        logger.info(f"  Steps: {num_inference_steps}")
        logger.info(f"  Guidance scale: {guidance_scale}")
        logger.info(f"  Resolution: {width}x{height}")
        logger.info(f"  Seed: {seed}")

        # Set seed if specified
        generator = None
        if seed != -1:
            generator = torch.Generator(device="cuda").manual_seed(seed)
            logger.info(f"Generator created with seed: {seed}")

        # Generate image
        logger.info("Starting image generation...")
        mem_before = torch.cuda.memory_allocated(0) / 1024**3
        logger.info(f"CUDA memory before generation: {mem_before:.2f} GB")

        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            generator=generator
        ).images[0]

        mem_after = torch.cuda.memory_allocated(0) / 1024**3
        logger.info(f"Image generated successfully!")
        logger.info(f"CUDA memory after generation: {mem_after:.2f} GB")

        # Convert to base64
        logger.info("Converting image to base64...")
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()
        img_size_mb = len(img_base64) / 1024 / 1024
        logger.info(f"Base64 image size: {img_size_mb:.2f} MB")

        result = {
            "image": img_base64,
            "seed": seed if seed != -1 else "random"
        }
        logger.info("Request completed successfully!")
        logger.info("="*60)
        return result

    except Exception as e:
        logger.error(f"ERROR in handler: {str(e)}", exc_info=True)
        logger.info("="*60)
        return {"error": str(e)}

runpod.serverless.start({"handler": handler})
