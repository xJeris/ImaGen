"""WAN 2.2 T2V MoE generator — dual-expert (high-noise + low-noise transformer) checkpoint, switched during denoising by diffusers' WanPipeline at a fixed boundary_ratio."""

import gc
import json
import re
import warnings

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel
from diffusers import BitsAndBytesConfig
from safetensors import safe_open

import config
from video_pipeline import VIDEO_SCHEDULER_MAP, WAN_FPS


def _is_wan_moe_model(model_path):
    """Check if a model directory contains a WAN T2V MoE pipeline (has both `transformer` and `transformer_2` subfolders; a dense checkpoint has only `transformer`)."""
    index_file = model_path / "model_index.json"
    if not index_file.exists():
        return False
    try:
        data = json.loads(index_file.read_text(encoding="utf-8"))
        class_name = data.get("_class_name", "")
        if "Wan" not in class_name:
            return False
    except Exception:
        return False
    return (model_path / "transformer").is_dir() and (model_path / "transformer_2").is_dir()


class WanMoEGenerator:
    """WAN 2.2 T2V MoE generator; constructs the standard WanPipeline with both `transformer` (high-noise) and `transformer_2` (low-noise), which diffusers switches between internally during denoising."""

    # Fraction of total timesteps where diffusers switches from the high-noise to low-noise expert; the value Wan-AI trained A14B with.
    BOUNDARY_RATIO = 0.875

    def __init__(self):
        self.pipe = None
        self._model_name = None
        self._interrupt = False
        self._transformer_keys = None  # cached for LoRA compat checks (transformer only)
        self._active_loras = []
        self._progress_callback = None
        self._num_steps = 0

    def get_available_video_models(self):
        """List WAN MoE models in models/wan_moe/ directory; named to match VideoGenerator/CogVideoXGenerator since this is wired into the same /api/video/* T2V endpoints."""
        config.WAN_MOE_DIR.mkdir(parents=True, exist_ok=True)
        models = []
        for item in config.WAN_MOE_DIR.iterdir():
            if item.is_dir() and _is_wan_moe_model(item):
                models.append(item.name)
        return sorted(models)

    def unload_model(self):
        """Free VRAM by unloading the current MoE model (both experts)."""
        self.pipe = None
        self._model_name = None
        self._transformer_keys = None
        self._active_loras = []
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_model(self, model_name, progress_callback=None):
        """Load a WAN T2V MoE model, quantizing both experts to 4-bit NF4."""
        if self.pipe is not None:
            self.unload_model()

        local_path = config.WAN_MOE_DIR / model_name

        if progress_callback:
            progress_callback(f"Loading WAN MoE: {model_name} (4-bit, dual expert)...")

        # Quantizes each ~14B expert from ~28GB to ~7GB; the pair fits within 24GB VRAM since enable_model_cpu_offload() keeps them from being resident simultaneously.
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        if progress_callback:
            progress_callback("Loading high-noise expert (transformer)...")

        transformer = WanTransformer3DModel.from_pretrained(
            str(local_path),
            subfolder="transformer",
            quantization_config=quant_config,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )

        if progress_callback:
            progress_callback("Loading low-noise expert (transformer_2)...")

        transformer_2 = WanTransformer3DModel.from_pretrained(
            str(local_path),
            subfolder="transformer_2",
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

        if progress_callback:
            progress_callback("Assembling pipeline...")

        self.pipe = WanPipeline.from_pretrained(
            str(local_path),
            transformer=transformer,
            transformer_2=transformer_2,
            vae=vae,
            boundary_ratio=self.BOUNDARY_RATIO,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )

        # Each component (including whichever expert is active) moves to GPU only when needed; the two experts never run simultaneously.
        self.pipe.enable_model_cpu_offload()

        if hasattr(self.pipe.vae, "enable_slicing"):
            self.pipe.vae.enable_slicing()

        # Only the high-noise expert's keys are cached — see _check_lora_compatible() for why checking both experts is skipped.
        self._transformer_keys = set(
            n for n, _ in self.pipe.transformer.named_parameters()
        )

        self._model_name = model_name
        if progress_callback:
            progress_callback(f"Ready — {model_name}")

    def _check_lora_compatible(self, lora_path: str) -> bool:
        """Check LoRA compatibility against the high-noise expert's keys only — per-expert compatibility is not reliably inferable from the file, so this is best-effort."""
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
        """List compatible LoRA files for the loaded MoE model, using the shared loras/wan/ directory (MoE has no LoRA directory of its own)."""
        lora_dir = config.VIDEO_ARCH_LORA_DIRS["WAN"]
        lora_dir.mkdir(parents=True, exist_ok=True)
        loras = []
        for f in lora_dir.iterdir():
            if f.suffix == ".safetensors":
                if self._check_lora_compatible(str(f)):
                    loras.append(f.name)
        return sorted(loras)

    def load_loras(self, lora_list):
        """Load and fuse one or more LoRAs (lora_list: list of (path, weight) tuples) — a LoRA's key names determine which expert(s) it actually affects."""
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
        """Switch the pipeline's scheduler by name."""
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
        """Check interrupt flag at each diffusion step and report progress."""
        if self._interrupt:
            raise self._Interrupted()
        if self._progress_callback and self._num_steps > 0:
            self._progress_callback(i + 1, self._num_steps)
        return callback_kwargs

    # A14B supports both resolutions natively; 720p is opt-in since it needs more VRAM than this app's usual 832x480 target.
    RESOLUTIONS = {
        "480p": (832, 480),
        "720p": (1280, 720),
    }

    def generate_latents(
        self,
        positive_prompt: str,
        negative_prompt: str = "",
        num_frames: int = 49,
        num_inference_steps: int = 30,
        guidance_scale: float = 5.0,
        seed: int = -1,
        scheduler_name: str = "UniPC",
        resolution: str = "480p",
    ):
        """Run diffusion steps and return raw latents tensor (no VAE decode), or None if interrupted. Same signature as VideoGenerator.generate_latents() plus `resolution` ("480p" default or "720p")."""
        self._interrupt = False
        self._num_steps = num_inference_steps
        self.set_scheduler(scheduler_name)

        generator = None
        if seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        width, height = self.RESOLUTIONS.get(resolution, self.RESOLUTIONS["480p"])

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

        return output.frames

    def _offload_for_decode(self):
        """Explicitly move both experts to CPU and VAE to GPU — enable_model_cpu_offload()'s hook chain never invokes the VAE, so whichever expert ran last would otherwise stay resident through decode."""
        if self.pipe is None:
            return
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if getattr(self.pipe, "transformer", None) is not None:
            self.pipe.transformer.to("cpu")
        if getattr(self.pipe, "transformer_2", None) is not None:
            self.pipe.transformer_2.to("cpu")
        self.pipe.vae.to(device)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def decode_latents(self, latents):
        """Decode latents through the VAE and return a list of PIL frames (same WAN VAE denormalization as the other WAN generators)."""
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
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
            writer.append_data(arr)
        writer.close()
        return output_path
