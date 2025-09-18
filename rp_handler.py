import runpod
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
import base64
import io
from PIL import Image
import gc

# Global model variable
pipe = None

def load_janku_model():
    """Load JANKU model from Hugging Face"""
    global pipe

    if pipe is not None:
        return pipe

    print("Loading JANKU model...")

    try:
        # Load from your Hugging Face repository
        pipe = StableDiffusionPipeline.from_pretrained(
            "yourusername/janku-model",  # Replace with your repo
            torch_dtype=torch.float16,
            safety_checker=None,
            requires_safety_checker=False,
            use_safetensors=True
        )

        pipe = pipe.to("cuda")

        # Better scheduler for quality
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

        # Memory optimizations
        pipe.enable_attention_slicing()
        pipe.enable_model_cpu_offload()

        print("JANKU model loaded successfully!")
        return pipe

    except Exception as e:
        print(f"Error loading model: {e}")
        raise

def handler(event):
    """Serverless handler function"""
    try:
        # Get input parameters
        input_data = event.get("input", {})
        prompt = input_data.get("prompt", "")
        negative_prompt = input_data.get("negative_prompt", "blurry, low quality, distorted")
        steps = input_data.get("steps", 25)
        guidance_scale = input_data.get("guidance_scale", 7.5)
        width = input_data.get("width", 512)
        height = input_data.get("height", 512)
        seed = input_data.get("seed", None)

        if not prompt:
            return {"error": "Prompt is required"}

        # Load model
        global pipe
        if pipe is None:
            pipe = load_janku_model()

        print(f"Generating: {prompt[:50]}...")

        # Set up generator
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cuda").manual_seed(seed)

        # Generate image
        with torch.autocast("cuda"):
            result = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                generator=generator
            )

        image = result.images[0]

        # Convert to base64
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        img_base64 = base64.b64encode(buffer.getvalue()).decode()

        # Cleanup
        torch.cuda.empty_cache()
        gc.collect()

        return {
            "image_base64": img_base64,
            "prompt": prompt,
            "seed": seed if seed else "random",
            "steps": steps,
            "guidance_scale": guidance_scale,
            "model": "JANKU"
        }

    except Exception as e:
        print(f"Handler error: {e}")
        return {"error": str(e)}

# Start serverless
runpod.serverless.start({"handler": handler})
