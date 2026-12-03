import os
from pathlib import Path

import torch

# Reduce CUDA memory fragmentation (must be set before any CUDA calls)
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "garbage_collection_threshold:0.9,max_split_size_mb:512",
)

# Paths
PROJECT_ROOT = Path(__file__).parent
MODEL_CACHE_DIR = PROJECT_ROOT / "models"
LORA_DIR = PROJECT_ROOT / "loras"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
UPSCALER_DIR = PROJECT_ROOT / "upscalers"
PROFILES_DIR = PROJECT_ROOT / "profiles"
VAE_DIR = PROJECT_ROOT / "models" / "vaes"
ANIMATEDIFF_DIR = PROJECT_ROOT / "models" / "animatediff"

# Default model (used on first run to download)
DEFAULT_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_MODEL_NAME = "sdxl-base"

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# CUDA performance: enable TF32 tensor cores and cuDNN autotuner.
# TF32 uses NVIDIA tensor cores (Ampere+) for ~3-5x faster matmul/conv at fp32
# with negligible precision loss. cuDNN benchmark auto-selects the fastest
# kernel for each conv shape (small one-time cost on first run).
if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

# Inference defaults
DEFAULT_STEPS = 30
DEFAULT_GUIDANCE_SCALE = 7.5
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_SEED = -1
DEFAULT_BATCH_SIZE = 1

# Prompt defaults (loaded from text files)
_pos_file = PROJECT_ROOT / "default_positive.txt"
_neg_file = PROJECT_ROOT / "default_negative.txt"
DEFAULT_POSITIVE = " ".join(_pos_file.read_text(encoding="utf-8").split()) if _pos_file.exists() else ""
DEFAULT_NEGATIVE = " ".join(_neg_file.read_text(encoding="utf-8").split()) if _neg_file.exists() else ""

# Training defaults
LORA_RANK = 4
TRAINING_STEPS = 500
LEARNING_RATE = 1e-4
TRAIN_BATCH_SIZE = 1

# ── Multi-architecture support ──
ARCHITECTURES = ["SDXL / SD 1.5", "Pony", "Illustrious", "Flux", "Krea 2"]

# Architectures that support img2img / inpainting (shown in I2I tab dropdown)
I2I_ARCHITECTURES = [a for a in ARCHITECTURES if a != "Krea 2"]

# Architectures that support ControlNet
CONTROLNET_ARCHITECTURES = [a for a in ARCHITECTURES if a != "Krea 2"]
CONTROLNET_DIR = MODEL_CACHE_DIR / "controlnet"

ARCH_MODEL_DIRS = {
    "SDXL / SD 1.5": MODEL_CACHE_DIR / "sdxl",
    "Pony": MODEL_CACHE_DIR / "pony",
    "Illustrious": MODEL_CACHE_DIR / "illustrious",
    "Flux": MODEL_CACHE_DIR / "flux",
    "Krea 2": MODEL_CACHE_DIR / "krea2",
}

ARCH_LORA_DIRS = {
    "SDXL / SD 1.5": LORA_DIR / "sdxl",
    "Pony": LORA_DIR / "pony",
    "Illustrious": LORA_DIR / "illustrious",
    "Flux": LORA_DIR / "flux",
    "Krea 2": LORA_DIR / "krea2",
}

ARCH_DEFAULTS = {
    "SDXL / SD 1.5": {
        "steps": 30,
        "guidance_scale": 7.5,
        "width": 1024,
        "height": 1024,
        "scheduler": "Euler",
    },
    "Pony": {
        "steps": 25,
        "guidance_scale": 3.0,
        "width": 1024,
        "height": 1024,
        "scheduler": "Euler Ancestral",
    },
    "Illustrious": {
        "steps": 28,
        "guidance_scale": 5.0,
        "width": 1024,
        "height": 1024,
        "scheduler": "Euler Ancestral",
    },
    "Flux": {
        "steps": 20,
        "guidance_scale": 3.5,
        "width": 512,
        "height": 512,
        "scheduler": "Euler",
    },
    "Krea 2": {
        "steps": 8,
        "guidance_scale": 0.0,
        "width": 1024,
        "height": 1024,
        "scheduler": "Euler",
    },
}

# ── Video multi-architecture support ──
COGVIDEOX_DIR = MODEL_CACHE_DIR / "cogvideox"
COGVIDEOX_LORA_DIR = LORA_DIR / "cogvideox"
WAN_I2V_DIR = MODEL_CACHE_DIR / "wan_i2v"
WAN_FLF2V_DIR = MODEL_CACHE_DIR / "wan_flf2v"
WAN_MOE_DIR = MODEL_CACHE_DIR / "wan_moe"

VIDEO_ARCHITECTURES = ["WAN", "WAN MoE", "CogVideoX"]

VIDEO_ARCH_MODEL_DIRS = {
    "WAN": MODEL_CACHE_DIR / "wan",
    "WAN MoE": WAN_MOE_DIR,
    "CogVideoX": COGVIDEOX_DIR,
}

VIDEO_ARCH_LORA_DIRS = {
    "WAN": LORA_DIR / "wan",
    # WAN MoE LoRA compatibility is checked against the shared WAN LoRA
    # directory — see WanMoEGenerator._check_lora_compatible() for why MoE
    # doesn't get its own LoRA directory.
    "WAN MoE": LORA_DIR / "wan",
    "CogVideoX": COGVIDEOX_LORA_DIR,
}

VIDEO_ARCH_DEFAULTS = {
    "WAN": {
        "steps": 25,
        "guidance_scale": 9.0,
        "fps": 24,
        "width": 832,
        "height": 480,
        "scheduler": "UniPC",
        "schedulers": ["UniPC", "Euler", "DPM++ 2M"],
    },
    "WAN MoE": {
        # Wan2.2-T2V-A14B is MoE (dual expert) but still a 14B-class model —
        # same step/guidance defaults as the dense WAN 14B checkpoint.
        "steps": 25,
        "guidance_scale": 9.0,
        "fps": 24,
        "width": 832,
        "height": 480,
        "scheduler": "UniPC",
        "schedulers": ["UniPC", "Euler", "DPM++ 2M"],
    },
    "CogVideoX": {
        "steps": 50,
        "guidance_scale": 6.0,
        "fps": 8,
        "width": 720,
        "height": 480,
        "scheduler": "DDIM",
        "schedulers": ["DDIM", "DPM++"],
    },
}

# Auto-create architecture subdirectories
for _d in (list(ARCH_MODEL_DIRS.values()) + list(ARCH_LORA_DIRS.values())
           + list(VIDEO_ARCH_MODEL_DIRS.values()) + list(VIDEO_ARCH_LORA_DIRS.values())
           + [VAE_DIR, PROFILES_DIR, WAN_I2V_DIR, WAN_FLF2V_DIR, WAN_MOE_DIR, CONTROLNET_DIR]):
    _d.mkdir(parents=True, exist_ok=True)
