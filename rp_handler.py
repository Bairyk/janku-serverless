import runpod
import torch
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler
import base64
import io
from PIL import Image
import gc
import os

# Global model variable
pipe = None

def load_model():
    """Load JANKU model from local safetensors file"""
    global pipe

    if pipe is not None:
        return pipe

    print("Loading JANKU model...")

    try:
        model_path = os.getenv("MODEL_PATH", "/app/models/JANKUV5TrainedNoobai_v50.safetensors")

        # Check if model exists
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")

        print(f"Loading model from {model_path}")

        # Load SDXL pipeline with safetensors model
        pipe = StableDiffusionXLPipeline.from_single_file(
            model_path,
            torch_dtype=torch.float16,
            use_safetensors=True,
            variant="fp16"
        )

        pipe = pipe.to("cuda")

        # Use Euler Ancestral scheduler (good for anime/illustration models)
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

        # Memory optimizations
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
        if hasattr(pipe, 'enable_model_cpu_offload'):
            pipe.enable_model_cpu_offload()

        # Enable xformers if available
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("xformers memory efficient attention enabled")
        except Exception as e:
            print(f"Could not enable xformers: {e}")

        print("JANKU model loaded successfully!")
        return pipe

    except Exception as e:
        print(f"Error loading model: {e}")
        raise

def handler(event):
    """RunPod serverless handler function"""
    try:
        # Get input parameters
        input_data = event.get("input", {})
        prompt = input_data.get("prompt", "")
        negative_prompt = input_data.get("negative_prompt", "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry")
        steps = input_data.get("steps", 28)
        guidance_scale = input_data.get("guidance_scale", 7.0)
        width = input_data.get("width", 1024)
        height = input_data.get("height", 1024)
        seed = input_data.get("seed", None)
        num_images = input_data.get("num_images", 1)

        if not prompt:
            return {"error": "Prompt is required"}

        # Load model
        global pipe
        if pipe is None:
            pipe = load_model()

        print(f"Generating {num_images} image(s): {prompt[:100]}...")

        # Set up generator
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cuda").manual_seed(seed)

        # Generate images
        images_b64 = []

        for i in range(num_images):
            print(f"Generating image {i+1}/{num_images}")

            with torch.autocast("cuda"):
                result = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height,
                    generator=generator,
                    num_images_per_prompt=1
                )

            image = result.images[0]

            # Convert to base64
            buffer = io.BytesIO()
            image.save(buffer, format='PNG')
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            images_b64.append(f"data:image/png;base64,{img_base64}")

        # Cleanup
        torch.cuda.empty_cache()
        gc.collect()

        return {
            "images": images_b64,
            "info": f"Generated {num_images} image(s) with JANKU model",
            "parameters": {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "seed": seed if seed else "random",
                "steps": steps,
                "guidance_scale": guidance_scale,
                "width": width,
                "height": height,
                "model": "JANKUV5TrainedNoobai_v50"
            }
        }

    except Exception as e:
        print(f"Handler error: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

# Start RunPod serverless
if __name__ == "__main__":
    print("Starting RunPod Serverless...")
    runpod.serverless.start({"handler": handler})
