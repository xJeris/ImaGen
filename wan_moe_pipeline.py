"""
wan_moe_pipeline.py
WAN 2.2 T2V MoE (Mixture-of-Experts) generator.

Wan2.2-T2V-A14B is the only 14B-class T2V checkpoint Wan-AI has released for
2.2 — there is no dense 14B T2V model. It ships as a dual-expert MoE: a
high-noise transformer and a low-noise transformer ("transformer_2"),
switched during denoising at a fixed boundary_ratio. Both experts are ~14B
params each but run sequentially (never simultaneously), so VRAM at inference
is comparable to the existing single-expert 14B WAN models — the disk
footprint is roughly double since both experts need their own weights.

diffusers 0.39.0's WanPipeline natively supports this: __init__ accepts
transformer, transformer_2, and boundary_ratio directly, and the pipeline's
own denoising loop handles switching experts internally. No hand-written
swap logic is needed here — this module only has to load and quantize both
experts and construct the pipeline correctly.

This is kept in its own file (rather than folded into video_pipeline.py)
because the dual-expert loading logic is substantial enough to deserve
separation — mirroring the precedent set by krea2_pipeline.py being split
out from pipeline.py.
"""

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
    """Check if a model directory contains a WAN T2V MoE pipeline.

    MoE checkpoints are distinguished from a dense WAN checkpoint by having
    both a `transformer` AND a `transformer_2` subfolder on disk — a dense
    checkpoint only ever has `transformer`.
    """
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
    """WAN 2.2 T2V MoE generator (dual-expert, boundary-ratio switched).

    Uses the standard WanPipeline (same class as base T2V) but constructed
    with both `transformer` (high-noise expert) and `transformer_2`
    (low-noise expert), plus `boundary_ratio`. diffusers handles the
    expert switch internally during its denoising loop.
    """

    # Fraction of total timesteps at which diffusers switches from the
    # high-noise expert (transformer) to the low-noise expert (transformer_2).
    # This is the value Wan-AI trained the A14B checkpoint with.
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
        """List WAN MoE models in models/wan_moe/ directory.

        Named get_available_video_models() (rather than get_available_models(),
        which WanI2VGenerator/WanFLF2VGenerator use) because WanMoEGenerator
        is wired into the existing /api/video/* T2V endpoints alongside
        VideoGenerator/CogVideoXGenerator, which both use this method name.
        """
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

        # Both experts are ~14B params — quantize each from ~28GB to ~7GB so
        # the pair fits comfortably within 24GB VRAM (they're never resident
        # on GPU simultaneously thanks to enable_model_cpu_offload()).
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

        # Sequential CPU offload: each component (including whichever expert
        # is active) moves to GPU only when needed. The two experts never run
        # simultaneously, so peak VRAM stays close to a single 14B model.
        self.pipe.enable_model_cpu_offload()

        if hasattr(self.pipe.vae, "enable_slicing"):
            self.pipe.vae.enable_slicing()

        # Cache transformer key names for LoRA compatibility checks.
        # Only the high-noise expert's keys are cached — see
        # _check_lora_compatible() for why checking both experts is skipped.
        self._transformer_keys = set(
            n for n, _ in self.pipe.transformer.named_parameters()
        )

        self._model_name = model_name
        if progress_callback:
            progress_callback(f"Ready — {model_name}")

    def _check_lora_compatible(self, lora_path: str) -> bool:
        """Check if a LoRA file is compatible with the loaded MoE model.

        MoE LoRA compatibility is genuinely ambiguous: a WAN LoRA trained for
        a dense checkpoint may only target one of the two experts, both, or
        neither, and there's no reliable way to tell from the file alone
        which expert(s) it was trained against. Rather than over-engineer a
        per-expert compatibility heuristic, this checks key overlap against
        the high-noise expert's ("transformer") parameter names only — the
        same approach the other WAN generators use for their single
        transformer. This is best-effort: a LoRA that matches transformer_2
        well but not transformer may be filtered out incorrectly, and vice
        versa a LoRA could pass this check but apply cleanly to only one
        expert at inference time.
        """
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
        """List compatible LoRA files for the loaded MoE model.

        Uses the shared WAN LoRA directory (loras/wan/) like the other WAN
        generators — MoE doesn't get its own LoRA directory.
        """
        lora_dir = config.VIDEO_ARCH_LORA_DIRS["WAN"]
        lora_dir.mkdir(parents=True, exist_ok=True)
        loras = []
        for f in lora_dir.iterdir():
            if f.suffix == ".safetensors":
                if self._check_lora_compatible(str(f)):
                    loras.append(f.name)
        return sorted(loras)

    def load_loras(self, lora_list):
        """Load and fuse one or more LoRAs.

        NOTE: diffusers' load_lora_weights()/fuse_lora() apply to whichever
        transformer(s) the LoRA's key names target. For a MoE pipeline with
        both `transformer` and `transformer_2` present, a LoRA trained for a
        single dense transformer will generally only match (and therefore
        only affect) one of the two experts. This is accepted as a known
        limitation rather than something this module tries to fix — see
        _check_lora_compatible() for the related compatibility-check caveat.

        Args:
            lora_list: list of (path, weight) tuples.
        """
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

    # Resolution presets. Unlike the dedicated FLF2V checkpoint (720p-only)
    # or the base WAN T2V/I2V models (480p-only in this app), Wan-AI's
    # Wan2.2-T2V-A14B officially supports BOTH 480p and 720p natively. 720p
    # is exposed as an opt-in choice since it needs meaningfully more VRAM
    # than this app's usual 832x480 target — some users running this project
    # may have more VRAM headroom than the 24GB RTX 4090 primary dev box.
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
        """Run diffusion steps and return raw latents (no VAE decode).

        Same signature as VideoGenerator.generate_latents() plus an added
        `resolution` parameter — this is a plain T2V model (no source
        image), so aside from that it falls through the generic dispatch
        branch in video_chunker.generate_video_chunked() cleanly.

        Args:
            resolution: "480p" (832x480, default) or "720p" (1280x720).
                Defaults to 480p for backward compatibility / VRAM safety —
                720p is an explicit opt-in.

        Returns latents tensor on success, or None if interrupted.
        """
        self._interrupt = False
        self._num_steps = num_inference_steps
        self.set_scheduler(scheduler_name)

        generator = None
        if seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        # --- RESOLUTION ---
        # Wan-AI's A14B checkpoint supports both 480p and 720p natively.
        # Default stays 480p; 720p is opt-in via the `resolution` param.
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

        # output.frames contains raw latents when output_type="latent"
        return output.frames

    def _offload_for_decode(self):
        """Force BOTH experts off the GPU before VAE decode.

        enable_model_cpu_offload() only moves a submodule to CPU when the
        *next* submodule in its hook chain is invoked — nothing in the WAN
        pipeline calls the VAE through that chain after the last diffusion
        step, so whichever expert ran last would otherwise stay resident on
        GPU through decode. This matters even more here than for FLF2V:
        with two 14B experts in the hook chain instead of one, there's more
        that could be left stranded on GPU. Move both transformers to CPU
        explicitly and bring the (much smaller) VAE onto GPU.
        """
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
        """Decode latents through the VAE and return a list of PIL frames.

        Identical WAN VAE denormalization logic used by VideoGenerator /
        WanI2VGenerator / WanFLF2VGenerator.
        """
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
            # Convert float [0,1] to uint8 [0,255] if needed
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
            writer.append_data(arr)
        writer.close()
        return output_path
