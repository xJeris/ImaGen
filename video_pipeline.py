import gc
import json
import re
import warnings

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel
from diffusers import BitsAndBytesConfig
from diffusers import (
    UniPCMultistepScheduler,
    DPMSolverMultistepScheduler,
    FlowMatchEulerDiscreteScheduler,
)
from safetensors import safe_open

import config

# Lazy import for I2V pipeline, avoids loading it at startup.
WanImageToVideoPipeline = None

# Each scheduler is instantiated via from_config() to inherit flow_shift/prediction_type from the original.
VIDEO_SCHEDULER_MAP = {
    "UniPC": UniPCMultistepScheduler,
    "Euler": FlowMatchEulerDiscreteScheduler,
    "DPM++ 2M": DPMSolverMultistepScheduler,
}
VIDEO_SCHEDULER_NAMES = list(VIDEO_SCHEDULER_MAP.keys())

# Default FPS for WAN video export.
WAN_FPS = 24


def estimate_video_vram_gb(num_frames: int, width: int = 832, height: int = 480, is_lite: bool = True) -> float:
    """Estimate peak VRAM usage in GB for a WAN video generation (empirical RTX 4090 approximation, scaled by pixel area for non-832x480 resolutions)."""
    baseline_pixels = 832 * 480
    res_scale = (width * height) / baseline_pixels

    # Base VRAM is model weights + text encoder + scheduler state; per-frame is the latent tensor + transformer activations.
    if is_lite:
        base_gb = 5.0
        per_frame_gb = 0.025 * res_scale
    else:
        base_gb = 7.0
        per_frame_gb = 0.02 * res_scale

    diffusion_gb = base_gb + num_frames * per_frame_gb

    # Chunked decode bounds peak VRAM to one batch rather than total frame count.
    vae_decode_gb = 2.0 * max(res_scale, 1.0) + num_frames * 0.015 * res_scale

    # 1.3B keeps everything on GPU so diffusion/VAE overlap; 14B offloads the transformer before VAE decode runs.
    if is_lite:
        peak_gb = max(diffusion_gb, base_gb + vae_decode_gb)
    else:
        peak_gb = max(diffusion_gb, vae_decode_gb + 1.0)

    return round(peak_gb, 1)


def get_available_vram_gb() -> float | None:
    """Return free VRAM in GB, or None if no CUDA GPU."""
    if not torch.cuda.is_available():
        return None
    free, _ = torch.cuda.mem_get_info()
    return round(free / (1024 ** 3), 1)


def get_total_vram_gb() -> float | None:
    """Return total VRAM in GB, or None if no CUDA GPU."""
    if not torch.cuda.is_available():
        return None
    _, total = torch.cuda.mem_get_info()
    return round(total / (1024 ** 3), 1)


def _is_wan_model(model_path):
    """Check if a model directory contains a WAN video pipeline."""
    index_file = model_path / "model_index.json"
    if not index_file.exists():
        return False
    try:
        data = json.loads(index_file.read_text(encoding="utf-8"))
        class_name = data.get("_class_name", "")
        return "Wan" in class_name
    except Exception:
        return False


class VideoGenerator:
    def __init__(self):
        self.pipe = None
        self._model_name = None
        self._interrupt = False
        self._transformer_keys = None  # cached for LoRA compat checks
        self._active_loras = []

    def get_available_video_models(self):
        """List WAN video models in models/wan/ directory."""
        model_dir = config.VIDEO_ARCH_MODEL_DIRS["WAN"]
        model_dir.mkdir(parents=True, exist_ok=True)
        models = []
        for item in model_dir.iterdir():
            if item.is_dir() and _is_wan_model(item):
                models.append(item.name)
        return sorted(models)

    def unload_model(self):
        """Free VRAM by unloading the current video model."""
        self.pipe = None
        self._model_name = None
        self._transformer_keys = None
        self._active_loras = []
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_model(self, model_name, progress_callback=None):
        """Stable load for 4090: Simple Lite path and 4-bit Full path."""
        if self.pipe is not None:
            self.unload_model()

        local_path = config.VIDEO_ARCH_MODEL_DIRS["WAN"] / model_name
        is_lite = "1.3B" in model_name

        if progress_callback:
            mode_text = "Standard BF16" if is_lite else "4-bit Optimized"
            progress_callback(f"Loading {model_name} ({mode_text})...")

        if is_lite:
            # 1.3B fits entirely on GPU in bfloat16 (~5GB); bfloat16 avoids fp16 precision issues with WAN's 3D convolutions on Windows.
            self.pipe = WanPipeline.from_pretrained(
                str(local_path),
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
            self.pipe.to(config.DEVICE)

        else:
            # 14B: 4-bit NF4 quantization brings the transformer from ~28GB to ~7GB so it fits within 24GB VRAM.
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

            transformer = WanTransformer3DModel.from_pretrained(
                str(local_path),
                subfolder="transformer",
                quantization_config=quant_config,
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )

            vae = AutoencoderKLWan.from_pretrained(
                str(local_path),
                subfolder="vae",
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )

            self.pipe = WanPipeline.from_pretrained(
                str(local_path),
                transformer=transformer,
                vae=vae,
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
            # Moves each component to GPU only when active; transformer offloads before VAE decode so decode doesn't OOM.
            self.pipe.enable_model_cpu_offload()

        if hasattr(self.pipe.vae, "enable_slicing"):
            self.pipe.vae.enable_slicing()

        # torch.compile is disabled for video: inductor's extra VRAM for compilation buffers risks OOM on 24GB cards.

        # Cache transformer key names for LoRA compatibility checks.
        self._transformer_keys = set(
            n for n, _ in self.pipe.transformer.named_parameters()
        )

        self._model_name = model_name
        if progress_callback:
            progress_callback(f"Ready — {model_name}")

    def _check_lora_compatible(self, lora_path: str) -> bool:
        """Check if a LoRA file is compatible with the loaded video model."""
        if self._transformer_keys is None:
            return False

        try:
            with safe_open(lora_path, framework="pt") as f:
                lora_keys = list(f.keys())
        except Exception:
            return True

        if not lora_keys:
            return True

        transformer_lora_keys = [
            k for k in lora_keys
            if "transformer" in k.lower() or "lora_unet_" in k
        ]
        if not transformer_lora_keys:
            return True

        base_names = set()
        for k in transformer_lora_keys:
            base = re.sub(r'\.(lora_A|lora_B|lora_down|lora_up|alpha)\b.*', '', k)
            if base.startswith("transformer."):
                base = base[len("transformer."):]
            base_names.add(base + ".weight")

        if not base_names:
            return True

        matches = sum(1 for name in base_names if name in self._transformer_keys)
        ratio = matches / len(base_names)
        return ratio > 0.3

    def get_available_loras(self):
        """List compatible LoRA files for the loaded video model."""
        lora_dir = config.VIDEO_ARCH_LORA_DIRS["WAN"]
        lora_dir.mkdir(parents=True, exist_ok=True)
        loras = []
        for f in lora_dir.iterdir():
            if f.suffix == ".safetensors":
                if self._check_lora_compatible(str(f)):
                    loras.append(f.name)
        return sorted(loras)

    def load_loras(self, lora_list):
        """Load and fuse one or more LoRAs (lora_list: list of (path, weight) tuples)."""
        from pathlib import Path
        if self._active_loras:
            self.unload_loras()
        if not lora_list:
            return

        adapter_names = []
        adapter_weights = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Already found a")
            for i, (lora_path, weight) in enumerate(lora_list):
                p = Path(lora_path)
                name = f"lora_{i}"
                self.pipe.load_lora_weights(
                    str(p.parent), weight_name=p.name, adapter_name=name,
                )
                adapter_names.append(name)
                adapter_weights.append(weight)

        self.pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
        self.pipe.fuse_lora(adapter_names=adapter_names, safe_fusing=True)
        self._active_loras = list(lora_list)

    def unload_loras(self):
        """Remove all active LoRAs."""
        if self._active_loras:
            self.pipe.unfuse_lora()
            self.pipe.unload_lora_weights()
            self._active_loras = []

    def set_scheduler(self, scheduler_name: str):
        """Switch the pipeline's scheduler by name, suppressing warnings about keys unused by the new scheduler."""
        if self.pipe is None:
            return
        cls = VIDEO_SCHEDULER_MAP.get(scheduler_name)
        if cls is None:
            return
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*not expected.*")
            self.pipe.scheduler = cls.from_config(self.pipe.scheduler.config)

    def interrupt(self):
        """Signal the pipeline to stop after the current step."""
        self._interrupt = True
        if self.pipe is not None:
            self.pipe._interrupt = True

    @property
    def was_interrupted(self):
        """Check whether the last generation was interrupted."""
        return self._interrupt

    class _Interrupted(Exception):
        """Raised inside the callback to immediately abort generation."""
        pass

    def _step_callback(self, pipeline, i, t, callback_kwargs):
        """Check interrupt flag at each diffusion step."""
        if self._interrupt:
            raise self._Interrupted()
        return callback_kwargs

    def generate_latents(
        self,
        positive_prompt: str,
        negative_prompt: str = "",
        num_frames: int = 49,
        num_inference_steps: int = 30,
        guidance_scale: float = 5.0,
        seed: int = -1,
        scheduler_name: str = "UniPC",
    ):
        """Run diffusion steps and return raw latents tensor (no VAE decode), or None if interrupted."""
        self._interrupt = False
        self.set_scheduler(scheduler_name)

        generator = None
        if seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        # 480p for both models to keep VRAM within 24GB — 14B can do 720p but VAE decode often OOMs at 24GB.
        width, height = 832, 480

        kwargs = dict(
            prompt=positive_prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            width=width,
            height=height,
            callback_on_step_end=self._step_callback,
            output_type="latent",
        )

        try:
            with torch.inference_mode():
                output = self.pipe(**kwargs)
        except self._Interrupted:
            self._flush_vram()
            return None

        # output.frames contains raw latents when output_type="latent"
        return output.frames

    def decode_latents(self, latents):
        """Decode latents through the VAE and return a list of PIL frames."""
        latents = latents.to(self.pipe.vae.dtype)

        # Denormalize latents using VAE config (required by WAN pipeline)
        latents_mean = (
            torch.tensor(self.pipe.vae.config.latents_mean)
            .view(1, self.pipe.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = (
            1.0 / torch.tensor(self.pipe.vae.config.latents_std)
            .view(1, self.pipe.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents = latents / latents_std + latents_mean

        video = self.pipe.vae.decode(latents, return_dict=False)[0]
        frames = self.pipe.video_processor.postprocess_video(video, output_type="pil")
        # postprocess returns list of lists: [[PIL, PIL, ...]]
        if frames and isinstance(frames[0], list):
            frames = frames[0]
        return frames

    def _flush_vram(self):
        """Free cached VRAM after interruption."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def export_video(frames, output_path: str, fps: int = WAN_FPS):
        """Write a list of PIL frames to an MP4 file."""
        import imageio

        writer = imageio.get_writer(output_path, fps=fps, codec="libx264")
        for frame in frames:
            arr = np.asarray(frame)
            # Convert float [0,1] to uint8 [0,255] if needed
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
            writer.append_data(arr)
        writer.close()
        return output_path


# ── WAN Image-to-Video Generator ───────────────────────────────────────────

def _is_wan_i2v_model(model_path):
    """Check if a model directory contains a WAN Image-to-Video pipeline."""
    index_file = model_path / "model_index.json"
    if not index_file.exists():
        return False
    try:
        data = json.loads(index_file.read_text(encoding="utf-8"))
        class_name = data.get("_class_name", "")
        return "WanImageToVideo" in class_name
    except Exception:
        return False


class WanI2VGenerator:
    """WAN Image-to-Video generator; uses WanImageToVideoPipeline, a separate model from WAN T2V (different transformer + CLIP image encoder)."""

    def __init__(self):
        self.pipe = None
        self._model_name = None
        self._interrupt = False
        self._transformer_keys = None
        self._active_loras = []

    def get_available_models(self):
        """List WAN I2V models in models/wan_i2v/ directory."""
        config.WAN_I2V_DIR.mkdir(parents=True, exist_ok=True)
        models = []
        for item in config.WAN_I2V_DIR.iterdir():
            if item.is_dir() and _is_wan_i2v_model(item):
                models.append(item.name)
        return sorted(models)

    def unload_model(self):
        """Free VRAM by unloading the current I2V model."""
        self.pipe = None
        self._model_name = None
        self._transformer_keys = None
        self._active_loras = []
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_model(self, model_name, progress_callback=None):
        """Load a WAN Image-to-Video model with 4-bit quantization."""
        global WanImageToVideoPipeline
        if WanImageToVideoPipeline is None:
            from diffusers import WanImageToVideoPipeline as _WanI2V
            WanImageToVideoPipeline = _WanI2V

        if self.pipe is not None:
            self.unload_model()

        local_path = config.WAN_I2V_DIR / model_name

        if progress_callback:
            progress_callback(f"Loading WAN I2V: {model_name}...")

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        transformer_dir = local_path / "transformer"
        if transformer_dir.exists():
            from diffusers import WanTransformer3DModel as _Tx
            transformer = _Tx.from_pretrained(
                str(local_path),
                subfolder="transformer",
                quantization_config=quant_config,
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )

            vae = AutoencoderKLWan.from_pretrained(
                str(local_path),
                subfolder="vae",
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )

            self.pipe = WanImageToVideoPipeline.from_pretrained(
                str(local_path),
                transformer=transformer,
                vae=vae,
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
        else:
            self.pipe = WanImageToVideoPipeline.from_pretrained(
                str(local_path),
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )

        if progress_callback:
            progress_callback("Configuring pipeline...")

        self.pipe.enable_model_cpu_offload()

        if hasattr(self.pipe.vae, "enable_slicing"):
            self.pipe.vae.enable_slicing()

        self._transformer_keys = set(
            n for n, _ in self.pipe.transformer.named_parameters()
        )

        self._model_name = model_name
        if progress_callback:
            progress_callback(f"Ready — {model_name}")

    def get_available_loras(self):
        """List compatible LoRA files (uses WAN LoRA directory)."""
        lora_dir = config.VIDEO_ARCH_LORA_DIRS["WAN"]
        lora_dir.mkdir(parents=True, exist_ok=True)
        loras = []
        for f in lora_dir.iterdir():
            if f.suffix == ".safetensors":
                loras.append(f.name)
        return sorted(loras)

    def load_loras(self, lora_list):
        """Load and fuse LoRAs (same pattern as VideoGenerator)."""
        from pathlib import Path
        if self._active_loras:
            self.unload_loras()
        if not lora_list:
            return

        adapter_names = []
        adapter_weights = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Already found a")
            for i, (lora_path, weight) in enumerate(lora_list):
                p = Path(lora_path)
                name = f"lora_{i}"
                self.pipe.load_lora_weights(
                    str(p.parent), weight_name=p.name, adapter_name=name,
                )
                adapter_names.append(name)
                adapter_weights.append(weight)

        self.pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
        self.pipe.fuse_lora(adapter_names=adapter_names, safe_fusing=True)
        self._active_loras = list(lora_list)

    def unload_loras(self):
        """Remove all active LoRAs."""
        if self._active_loras:
            self.pipe.unfuse_lora()
            self.pipe.unload_lora_weights()
            self._active_loras = []

    def set_scheduler(self, scheduler_name: str):
        """Switch scheduler (same map as T2V WAN)."""
        if self.pipe is None:
            return
        cls = VIDEO_SCHEDULER_MAP.get(scheduler_name)
        if cls is None:
            return
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*not expected.*")
            self.pipe.scheduler = cls.from_config(self.pipe.scheduler.config)

    def interrupt(self):
        self._interrupt = True
        if self.pipe is not None:
            self.pipe._interrupt = True

    @property
    def was_interrupted(self):
        return self._interrupt

    class _Interrupted(Exception):
        pass

    def _step_callback(self, pipeline, i, t, callback_kwargs):
        if self._interrupt:
            raise self._Interrupted()
        return callback_kwargs

    def generate_latents(
        self,
        source_image,
        positive_prompt: str,
        negative_prompt: str = "",
        num_frames: int = 81,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        seed: int = -1,
        scheduler_name: str = "UniPC",
    ):
        """Run I2V diffusion and return raw latents tensor, or None if interrupted."""
        self._interrupt = False
        self.set_scheduler(scheduler_name)

        generator = None
        if seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        width, height = 832, 480

        kwargs = dict(
            image=source_image,
            prompt=positive_prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            width=width,
            height=height,
            callback_on_step_end=self._step_callback,
            output_type="latent",
        )

        try:
            with torch.inference_mode():
                output = self.pipe(**kwargs)
        except self._Interrupted:
            self._flush_vram()
            return None

        return output.frames

    def decode_latents(self, latents):
        """Decode latents through the WAN VAE (same as VideoGenerator)."""
        latents = latents.to(self.pipe.vae.dtype)

        latents_mean = (
            torch.tensor(self.pipe.vae.config.latents_mean)
            .view(1, self.pipe.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = (
            1.0 / torch.tensor(self.pipe.vae.config.latents_std)
            .view(1, self.pipe.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents = latents / latents_std + latents_mean

        video = self.pipe.vae.decode(latents, return_dict=False)[0]
        frames = self.pipe.video_processor.postprocess_video(video, output_type="pil")
        if frames and isinstance(frames[0], list):
            frames = frames[0]
        return frames

    def _flush_vram(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def export_video(frames, output_path: str, fps: int = WAN_FPS):
        """Write PIL frames to MP4."""
        import imageio

        writer = imageio.get_writer(output_path, fps=fps, codec="libx264")
        for frame in frames:
            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
            writer.append_data(arr)
        writer.close()
        return output_path


# ── WAN First-Last-Frame-to-Video Generator ────────────────────────────────

def _is_wan_flf2v_model(model_path):
    """Check if a model directory contains a WAN First-Last-Frame-to-Video pipeline."""
    index_file = model_path / "model_index.json"
    if not index_file.exists():
        return False
    try:
        data = json.loads(index_file.read_text(encoding="utf-8"))
        class_name = data.get("_class_name", "")
        # FLF2V checkpoints ship under the same WanImageToVideoPipeline class as I2V; weights are FLF2V-trained to accept `last_image`.
        return "WanImageToVideo" in class_name
    except Exception:
        return False


class WanFLF2VGenerator:
    """WAN First-Last-Frame-to-Video generator; uses WanImageToVideoPipeline with both `image` and `last_image` passed at inference time. 14B-only, no 1.3B variant."""

    def __init__(self):
        self.pipe = None
        self._model_name = None
        self._interrupt = False
        self._transformer_keys = None
        self._active_loras = []
        self._progress_callback = None
        self._num_steps = 0

    def get_available_models(self):
        """List WAN FLF2V models in models/wan_flf2v/ directory."""
        config.WAN_FLF2V_DIR.mkdir(parents=True, exist_ok=True)
        models = []
        for item in config.WAN_FLF2V_DIR.iterdir():
            if item.is_dir() and _is_wan_flf2v_model(item):
                models.append(item.name)
        return sorted(models)

    def unload_model(self):
        """Free VRAM by unloading the current FLF2V model."""
        self.pipe = None
        self._model_name = None
        self._transformer_keys = None
        self._active_loras = []
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_model(self, model_name, progress_callback=None):
        """Load a WAN FLF2V model with 4-bit quantization."""
        global WanImageToVideoPipeline
        if WanImageToVideoPipeline is None:
            from diffusers import WanImageToVideoPipeline as _WanI2V
            WanImageToVideoPipeline = _WanI2V

        if self.pipe is not None:
            self.unload_model()

        local_path = config.WAN_FLF2V_DIR / model_name

        if progress_callback:
            progress_callback(f"Loading WAN FLF2V: {model_name}...")

        # No lite variant exists for FLF2V — always quantize.
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        transformer_dir = local_path / "transformer"
        if transformer_dir.exists():
            from diffusers import WanTransformer3DModel as _Tx
            transformer = _Tx.from_pretrained(
                str(local_path),
                subfolder="transformer",
                quantization_config=quant_config,
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )

            vae = AutoencoderKLWan.from_pretrained(
                str(local_path),
                subfolder="vae",
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )

            self.pipe = WanImageToVideoPipeline.from_pretrained(
                str(local_path),
                transformer=transformer,
                vae=vae,
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
        else:
            self.pipe = WanImageToVideoPipeline.from_pretrained(
                str(local_path),
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )

        if progress_callback:
            progress_callback("Configuring pipeline...")

        self.pipe.enable_model_cpu_offload()

        if hasattr(self.pipe.vae, "enable_slicing"):
            self.pipe.vae.enable_slicing()

        self._transformer_keys = set(
            n for n, _ in self.pipe.transformer.named_parameters()
        )

        self._model_name = model_name
        if progress_callback:
            progress_callback(f"Ready — {model_name}")

    def get_available_loras(self):
        """List compatible LoRA files (uses WAN LoRA directory)."""
        lora_dir = config.VIDEO_ARCH_LORA_DIRS["WAN"]
        lora_dir.mkdir(parents=True, exist_ok=True)
        loras = []
        for f in lora_dir.iterdir():
            if f.suffix == ".safetensors":
                loras.append(f.name)
        return sorted(loras)

    def load_loras(self, lora_list):
        """Load and fuse LoRAs (same pattern as WanI2VGenerator)."""
        from pathlib import Path
        if self._active_loras:
            self.unload_loras()
        if not lora_list:
            return

        adapter_names = []
        adapter_weights = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Already found a")
            for i, (lora_path, weight) in enumerate(lora_list):
                p = Path(lora_path)
                name = f"lora_{i}"
                self.pipe.load_lora_weights(
                    str(p.parent), weight_name=p.name, adapter_name=name,
                )
                adapter_names.append(name)
                adapter_weights.append(weight)

        self.pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
        self.pipe.fuse_lora(adapter_names=adapter_names, safe_fusing=True)
        self._active_loras = list(lora_list)

    def unload_loras(self):
        """Remove all active LoRAs."""
        if self._active_loras:
            self.pipe.unfuse_lora()
            self.pipe.unload_lora_weights()
            self._active_loras = []

    def set_scheduler(self, scheduler_name: str):
        """Switch scheduler (same map as T2V WAN)."""
        if self.pipe is None:
            return
        cls = VIDEO_SCHEDULER_MAP.get(scheduler_name)
        if cls is None:
            return
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*not expected.*")
            self.pipe.scheduler = cls.from_config(self.pipe.scheduler.config)

    def interrupt(self):
        self._interrupt = True
        if self.pipe is not None:
            self.pipe._interrupt = True

    @property
    def was_interrupted(self):
        return self._interrupt

    class _Interrupted(Exception):
        pass

    def _step_callback(self, pipeline, i, t, callback_kwargs):
        if self._interrupt:
            raise self._Interrupted()
        if self._progress_callback and self._num_steps > 0:
            self._progress_callback(i + 1, self._num_steps)
        return callback_kwargs

    def generate_latents(
        self,
        source_image,
        last_image,
        positive_prompt: str,
        negative_prompt: str = "",
        num_frames: int = 81,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        seed: int = -1,
        scheduler_name: str = "UniPC",
    ):
        """Run FLF2V diffusion (source_image = first frame, last_image = last frame) and return raw latents, or None if interrupted."""
        self._interrupt = False
        self._num_steps = num_inference_steps
        self.set_scheduler(scheduler_name)

        generator = None
        if seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        # The only released FLF2V checkpoint is 720p-trained (no 480p variant) — generate natively at 1280x720.
        width, height = 1280, 720

        kwargs = dict(
            image=source_image,
            last_image=last_image,
            prompt=positive_prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            width=width,
            height=height,
            callback_on_step_end=self._step_callback,
            output_type="latent",
        )

        try:
            with torch.inference_mode():
                output = self.pipe(**kwargs)
        except self._Interrupted:
            self._flush_vram()
            return None

        return output.frames

    def _offload_for_decode(self):
        """Explicitly move the transformer to CPU and VAE to GPU — enable_model_cpu_offload()'s hook chain never invokes the VAE, so it wouldn't otherwise free GPU memory before decode."""
        if self.pipe is None:
            return
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.pipe.transformer.to("cpu")
        self.pipe.vae.to(device)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def decode_latents(self, latents):
        """Decode latents through the WAN VAE (same as WanI2VGenerator)."""
        latents = latents.to(self.pipe.vae.dtype)

        latents_mean = (
            torch.tensor(self.pipe.vae.config.latents_mean)
            .view(1, self.pipe.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = (
            1.0 / torch.tensor(self.pipe.vae.config.latents_std)
            .view(1, self.pipe.vae.config.z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents = latents / latents_std + latents_mean

        video = self.pipe.vae.decode(latents, return_dict=False)[0]
        frames = self.pipe.video_processor.postprocess_video(video, output_type="pil")
        if frames and isinstance(frames[0], list):
            frames = frames[0]
        return frames

    def _flush_vram(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def export_video(frames, output_path: str, fps: int = WAN_FPS):
        """Write PIL frames to MP4."""
        import imageio

        writer = imageio.get_writer(output_path, fps=fps, codec="libx264")
        for frame in frames:
            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
            writer.append_data(arr)
        writer.close()
        return output_path