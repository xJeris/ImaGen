import json
import gc
import warnings

import torch
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionInpaintPipeline,
    StableDiffusionXLPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLInpaintPipeline,
    EulerDiscreteScheduler,
    EulerAncestralDiscreteScheduler,
    DPMSolverMultistepScheduler,
    DDIMScheduler,
    UniPCMultistepScheduler,
)
from compel import Compel, ReturnedEmbeddingsType
from compel.embeddings_provider import SplitLongTextMode
from safetensors import safe_open

import config
from prompt_parser import parse_weighted_prompt

# Scheduler name -> (class, extra kwargs)
SCHEDULERS = {
    "Euler": (EulerDiscreteScheduler, {}),
    "Euler Ancestral": (EulerAncestralDiscreteScheduler, {}),
    "DPM++ 2M Karras": (DPMSolverMultistepScheduler, {"use_karras_sigmas": True, "final_sigmas_type": "sigma_min"}),
    "DPM++ SDE Karras": (DPMSolverMultistepScheduler, {"algorithm_type": "sde-dpmsolver++", "use_karras_sigmas": True, "final_sigmas_type": "sigma_min"}),
    "DDIM": (DDIMScheduler, {}),
    "UniPC": (UniPCMultistepScheduler, {}),
}

SCHEDULER_NAMES = list(SCHEDULERS.keys())


def detect_model_type(model_path):
    """Determine if a model is SDXL or SD 1.5: model_index.json for diffusers folders, file-size heuristic (>5GB) for single files."""
    if model_path.is_dir():
        index_file = model_path / "model_index.json"
        if index_file.exists():
            data = json.loads(index_file.read_text(encoding="utf-8"))
            class_name = data.get("_class_name", "")
            if "XL" in class_name:
                return "sdxl"
        return "sd15"
    else:
        size_gb = model_path.stat().st_size / (1024 ** 3)
        return "sdxl" if size_gb > 5.0 else "sd15"


class ImageGenerator:
    def __init__(self):
        self.pipe = None
        self.img2img_pipe = None
        self.inpaint_pipe = None
        self.compel_proc = None
        self._active_loras = []
        self._model_type = None
        self._model_name = None
        self._is_single_file = False
        self._interrupt = False
        self._cached_embeds = None
        self._vae_name = None
        self._progress_callback = None
        self._num_steps = 0

    def get_available_models(self):
        """List models in models/sdxl/ — both diffusers folders and single checkpoint files."""
        model_dir = config.ARCH_MODEL_DIRS["SDXL / SD 1.5"]
        model_dir.mkdir(parents=True, exist_ok=True)
        models = []
        for item in model_dir.iterdir():
            if item.is_dir() and (item / "model_index.json").exists():
                models.append(item.name)
            elif item.is_file() and item.suffix in (".safetensors", ".ckpt"):
                models.append(item.name)
        return sorted(models)

    def unload_model(self):
        """Free VRAM by unloading the current model."""
        self._active_loras = []
        self.pipe = None
        self.img2img_pipe = None
        self.inpaint_pipe = None
        self.compel_proc = None
        self._model_type = None
        self._model_name = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_available_vaes(self):
        """List VAE files in models/vaes/ directory."""
        config.VAE_DIR.mkdir(parents=True, exist_ok=True)
        vaes = []
        for item in config.VAE_DIR.iterdir():
            if item.is_file() and item.suffix == ".safetensors":
                vaes.append(item.name)
            elif item.is_dir():
                vaes.append(item.name)
        return ["Default"] + sorted(vaes)

    def load_vae(self, vae_name, progress_callback=None):
        """Swap the pipeline's VAE. Pass None or 'Default' for bundled VAE."""
        if not vae_name or vae_name == "Default":
            self._vae_name = None
            return
        if self.pipe is None:
            self._vae_name = vae_name
            return

        from diffusers import AutoencoderKL

        vae_path = config.VAE_DIR / vae_name
        if progress_callback:
            progress_callback(f"Loading VAE: {vae_name}...")

        if vae_path.is_file():
            vae = AutoencoderKL.from_single_file(
                str(vae_path), torch_dtype=config.DTYPE,
            )
        else:
            vae = AutoencoderKL.from_pretrained(
                str(vae_path), torch_dtype=config.DTYPE, local_files_only=True,
            )

        vae.to(config.DEVICE)
        if config.DEVICE == "cuda":
            vae.enable_tiling()

        self.pipe.vae = vae
        self._vae_name = vae_name

        self._build_img2img()
        self._build_inpaint()

        if progress_callback:
            progress_callback(f"VAE loaded: {vae_name}")

    def load_model(self, model_name=None, progress_callback=None):
        """Load a model by name from models/sdxl/; if model_name is None, downloads the default SDXL model on first run."""
        if self.pipe is not None:
            self.unload_model()

        model_dir = config.ARCH_MODEL_DIRS["SDXL / SD 1.5"]
        local_path = None

        if model_name:
            local_path = model_dir / model_name
            if not local_path.exists():
                raise FileNotFoundError(f"Model not found: {local_path}")
            self._is_single_file = local_path.is_file()
        else:
            self._is_single_file = False
            default_path = model_dir / config.DEFAULT_MODEL_NAME
            if default_path.exists():
                local_path = default_path
            else:
                if progress_callback:
                    progress_callback("Downloading model (first run, ~6.5GB)...")
                model_dir.mkdir(parents=True, exist_ok=True)
                try:
                    pipe = StableDiffusionXLPipeline.from_pretrained(
                        config.DEFAULT_MODEL_ID,
                        torch_dtype=config.DTYPE,
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to download the default SDXL model from "
                        f"'{config.DEFAULT_MODEL_ID}': {e}\n\n"
                        f"The repository may be unavailable. You can manually provide "
                        f"an SDXL or SD 1.5 model by placing a diffusers-format folder "
                        f"or a .safetensors/.ckpt checkpoint file into:\n"
                        f"  {model_dir}\n"
                        f"Any SDXL or SD 1.5 compatible model will work."
                    ) from e
                if progress_callback:
                    progress_callback("Saving model to local cache...")
                pipe.save_pretrained(str(default_path))
                del pipe
                gc.collect()
                local_path = default_path

        self._model_type = detect_model_type(local_path)
        self._model_name = local_path.name

        if progress_callback:
            progress_callback(f"Loading {self._model_name} ({self._model_type})...")

        if self._is_single_file:
            self._load_single_file(local_path)
        elif self._model_type == "sdxl":
            self._load_sdxl(local_path)
        else:
            self._load_sd15(local_path)

        self.pipe.scheduler = EulerDiscreteScheduler.from_config(
            self.pipe.scheduler.config
        )

        self.pipe.to(config.DEVICE)
        if config.DEVICE == "cuda":
            # Tiling lets the VAE handle hires fix at 1536+ px without an OOM
            self.pipe.vae.enable_tiling()
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                from diffusers.models.attention_processor import AttnProcessor2_0
                self.pipe.unet.set_attn_processor(AttnProcessor2_0())

        self._build_img2img()
        self._build_inpaint()

        if self._vae_name:
            self.load_vae(self._vae_name, progress_callback=progress_callback)

        self._init_compel()

        if progress_callback:
            progress_callback(f"Ready — {self._model_name}")

    def _load_sdxl(self, path):
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            str(path),
            torch_dtype=config.DTYPE,
            local_files_only=True,
        )

    def _load_sd15(self, path):
        self.pipe = StableDiffusionPipeline.from_pretrained(
            str(path),
            torch_dtype=config.DTYPE,
            local_files_only=True,
        )

    def _load_single_file(self, path):
        if self._model_type == "sdxl":
            self.pipe = StableDiffusionXLPipeline.from_single_file(
                str(path),
                torch_dtype=config.DTYPE,
            )
        else:
            self.pipe = StableDiffusionPipeline.from_single_file(
                str(path),
                torch_dtype=config.DTYPE,
            )

    def _build_img2img(self):
        if self._model_type == "sdxl":
            self.img2img_pipe = StableDiffusionXLImg2ImgPipeline(
                vae=self.pipe.vae,
                text_encoder=self.pipe.text_encoder,
                text_encoder_2=self.pipe.text_encoder_2,
                tokenizer=self.pipe.tokenizer,
                tokenizer_2=self.pipe.tokenizer_2,
                unet=self.pipe.unet,
                scheduler=self.pipe.scheduler,
            )
        else:
            self.img2img_pipe = StableDiffusionImg2ImgPipeline(
                vae=self.pipe.vae,
                text_encoder=self.pipe.text_encoder,
                tokenizer=self.pipe.tokenizer,
                unet=self.pipe.unet,
                scheduler=self.pipe.scheduler,
                safety_checker=None,
                feature_extractor=None,
            )

    def _build_inpaint(self):
        if self._model_type == "sdxl":
            self.inpaint_pipe = StableDiffusionXLInpaintPipeline(
                vae=self.pipe.vae,
                text_encoder=self.pipe.text_encoder,
                text_encoder_2=self.pipe.text_encoder_2,
                tokenizer=self.pipe.tokenizer,
                tokenizer_2=self.pipe.tokenizer_2,
                unet=self.pipe.unet,
                scheduler=self.pipe.scheduler,
            )
        else:
            self.inpaint_pipe = StableDiffusionInpaintPipeline(
                vae=self.pipe.vae,
                text_encoder=self.pipe.text_encoder,
                tokenizer=self.pipe.tokenizer,
                unet=self.pipe.unet,
                scheduler=self.pipe.scheduler,
                safety_checker=None,
                feature_extractor=None,
            )

    def _init_compel(self):
        if self._model_type == "sdxl":
            self.compel_proc = Compel(
                tokenizer=[self.pipe.tokenizer, self.pipe.tokenizer_2],
                text_encoder=[self.pipe.text_encoder, self.pipe.text_encoder_2],
                returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
                requires_pooled=[False, True],
                truncate_long_prompts=False,
                split_long_text_mode=SplitLongTextMode.PHRASES,
            )
        else:
            self.compel_proc = Compel(
                tokenizer=self.pipe.tokenizer,
                text_encoder=self.pipe.text_encoder,
                truncate_long_prompts=False,
                split_long_text_mode=SplitLongTextMode.PHRASES,
            )

    def _pad_embeds_to_same_length(self, pos_embeds, neg_embeds):
        # Compel's own pad helper reads conditioning_provider.empty_z, which is missing
        # on EmbeddingsProviderMulti (SDXL dual-tokenizer) — build it ourselves instead.
        provider = self.compel_proc.conditioning_provider
        if hasattr(provider, "empty_z"):
            empty_z = provider.empty_z
        else:
            empty_z = torch.cat([p.empty_z for p in provider.embedding_providers], dim=-1)
        return self.compel_proc.pad_conditioning_tensors_to_same_length(
            [pos_embeds, neg_embeds], precomputed_padding=empty_z
        )

    def set_scheduler(self, name: str):
        """Swap the scheduler on all pipelines by name."""
        if name not in SCHEDULERS:
            return
        cls, kwargs = SCHEDULERS[name]
        self.pipe.scheduler = cls.from_config(self.pipe.scheduler.config, **kwargs)
        if self.img2img_pipe is not None:
            self.img2img_pipe.scheduler = self.pipe.scheduler
        if self.inpaint_pipe is not None:
            self.inpaint_pipe.scheduler = self.pipe.scheduler

    def flush_vram(self):
        """Free cached VRAM between heavy phases (e.g. between hires upscale and img2img)."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def interrupt(self):
        """Signal the pipeline to stop after the current step."""
        self._interrupt = True
        for p in (self.pipe, self.img2img_pipe, self.inpaint_pipe):
            if p is not None:
                p._interrupt = True

    @property
    def was_interrupted(self):
        """Check whether the last generation was interrupted."""
        return self._interrupt

    def _check_lora_compatible(self, lora_path: str) -> bool:
        """Heuristic: SDXL LoRAs have 'text_encoder_2'/'lora_te2' keys, SD 1.5 LoRAs don't."""
        if self._model_type is None:
            return True

        try:
            with safe_open(lora_path, framework="pt") as f:
                lora_keys = set(f.keys())
        except Exception:
            return True

        if not lora_keys:
            return True

        has_te2 = any(
            "text_encoder_2" in k or "lora_te2_" in k
            for k in lora_keys
        )

        if self._model_type != "sdxl":
            return not has_te2

        has_te1_only = any(
            ("text_encoder." in k or "lora_te_" in k or "lora_te1_" in k)
            and "text_encoder_2" not in k and "lora_te2_" not in k
            for k in lora_keys
        )
        return not (has_te1_only and not has_te2)

    def _build_embeddings(self, prompt_text):
        """Build prompt embeddings. Returns (embeds, pooled) for SDXL, (embeds, None) for SD 1.5."""
        with torch.inference_mode():
            if self._model_type == "sdxl":
                conditioning, pooled = self.compel_proc(prompt_text)
                return conditioning, pooled
            else:
                conditioning = self.compel_proc(prompt_text)
                return conditioning, None

    def load_loras(self, lora_list):
        """Load and fuse one or more LoRAs; lora_list is [(path, weight), ...]."""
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
                print(f"[LoRA] Loading '{p.name}' (weight={weight}) ...")
                try:
                    self.pipe.load_lora_weights(
                        str(p.parent), weight_name=p.name, adapter_name=name,
                    )
                    adapter_names.append(name)
                    adapter_weights.append(weight)
                    print(f"[LoRA] '{p.name}' loaded successfully.")
                except Exception as e:
                    print(f"[LoRA] FAILED to load '{p.name}': {e}")

        if not adapter_names:
            print("[LoRA] No LoRAs were loaded successfully.")
            return

        self.pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
        self.pipe.fuse_lora(adapter_names=adapter_names, safe_fusing=True)
        self._active_loras = list(lora_list)
        print(f"[LoRA] Fuse complete. Active LoRAs: {[Path(p).name for p, _ in self._active_loras]}")

    def unload_loras(self):
        """Remove all active LoRAs."""
        if self._active_loras:
            self.pipe.unfuse_lora()
            self.pipe.unload_lora_weights()
            self._active_loras = []

    def _step_callback(self, pipeline, i, t, callback_kwargs):
        """Check interrupt flag and report progress at each diffusion step."""
        if self._interrupt:
            pipeline._interrupt = True
        if self._progress_callback and self._num_steps > 0:
            self._progress_callback(i + 1, self._num_steps)
        return callback_kwargs

    def generate(
        self,
        positive_prompt: str,
        negative_prompt: str = "",
        steps: int = config.DEFAULT_STEPS,
        guidance_scale: float = config.DEFAULT_GUIDANCE_SCALE,
        width: int = config.DEFAULT_WIDTH,
        height: int = config.DEFAULT_HEIGHT,
        seed: int = config.DEFAULT_SEED,
        scheduler_name: str = "Euler",
        offload_encoders: bool = False,
        keep_encoders_offloaded: bool = False,
        batch_size: int = 1,
    ):
        """Generate image(s) from text prompts. Returns a single PIL Image, or a list when batch_size > 1."""
        self._interrupt = False
        self._num_steps = steps
        self.set_scheduler(scheduler_name)

        parsed_pos = parse_weighted_prompt(positive_prompt)
        parsed_neg = parse_weighted_prompt(negative_prompt) if negative_prompt else ""

        pos_embeds, pos_pooled = self._build_embeddings(parsed_pos)
        neg_embeds, neg_pooled = self._build_embeddings(parsed_neg if parsed_neg else "")
        pos_embeds, neg_embeds = self._pad_embeds_to_same_length(pos_embeds, neg_embeds)

        self._cached_embeds = (pos_embeds, pos_pooled, neg_embeds, neg_pooled)

        # Embeddings are already computed, so encoders can move to CPU to free VRAM for the UNet; _execution_device is patched so diffusers doesn't infer CPU from them
        if offload_encoders and config.DEVICE == "cuda":
            self.pipe.text_encoder.to("cpu")
            if hasattr(self.pipe, "text_encoder_2") and self.pipe.text_encoder_2 is not None:
                self.pipe.text_encoder_2.to("cpu")
            self.flush_vram()

            _orig_exec = type(self.pipe)._execution_device.fget
            type(self.pipe)._execution_device = property(
                lambda self_pipe: torch.device("cuda")
            )

        generator = None
        if seed >= 0:
            generator = torch.Generator(device=config.DEVICE).manual_seed(seed)

        kwargs = dict(
            prompt_embeds=pos_embeds,
            negative_prompt_embeds=neg_embeds,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            generator=generator,
            callback_on_step_end=self._step_callback,
        )

        if self._model_type == "sdxl":
            kwargs["pooled_prompt_embeds"] = pos_pooled
            kwargs["negative_pooled_prompt_embeds"] = neg_pooled

        if batch_size > 1:
            kwargs["num_images_per_prompt"] = batch_size

        images = self.pipe(**kwargs).images

        if offload_encoders and config.DEVICE == "cuda":
            type(self.pipe)._execution_device = property(_orig_exec)
            if not keep_encoders_offloaded:
                self.pipe.text_encoder.to(config.DEVICE)
                if hasattr(self.pipe, "text_encoder_2") and self.pipe.text_encoder_2 is not None:
                    self.pipe.text_encoder_2.to(config.DEVICE)

        return images if batch_size > 1 else images[0]

    def img2img(
        self,
        source_image,
        positive_prompt: str,
        negative_prompt: str = "",
        strength: float = 0.7,
        steps: int = config.DEFAULT_STEPS,
        guidance_scale: float = config.DEFAULT_GUIDANCE_SCALE,
        seed: int = config.DEFAULT_SEED,
        scheduler_name: str = "Euler",
        offload_encoders: bool = False,
        use_cached_embeds: bool = False,
    ):
        """Generate a new image from a source image + text prompts. Returns a PIL Image."""
        self._interrupt = False
        self._num_steps = steps
        self.set_scheduler(scheduler_name)

        source_image = source_image.convert("RGB")

        if use_cached_embeds and self._cached_embeds is not None:
            pos_embeds, pos_pooled, neg_embeds, neg_pooled = self._cached_embeds
        else:
            parsed_pos = parse_weighted_prompt(positive_prompt)
            parsed_neg = parse_weighted_prompt(negative_prompt) if negative_prompt else ""
            pos_embeds, pos_pooled = self._build_embeddings(parsed_pos)
            neg_embeds, neg_pooled = self._build_embeddings(parsed_neg if parsed_neg else "")
            pos_embeds, neg_embeds = self._pad_embeds_to_same_length(pos_embeds, neg_embeds)

        # diffusers infers pipeline device from the first nn.Module component, so _execution_device must be patched whenever encoders sit on CPU to avoid a device mismatch
        encoders_already_offloaded = (
            config.DEVICE == "cuda"
            and next(self.pipe.text_encoder.parameters()).device.type == "cpu"
        )

        if offload_encoders and config.DEVICE == "cuda" and not encoders_already_offloaded:
            self.pipe.text_encoder.to("cpu")
            if hasattr(self.pipe, "text_encoder_2") and self.pipe.text_encoder_2 is not None:
                self.pipe.text_encoder_2.to("cpu")
            self.flush_vram()

        needs_device_patch = offload_encoders or encoders_already_offloaded
        if needs_device_patch and config.DEVICE == "cuda":
            _orig_exec = type(self.img2img_pipe)._execution_device.fget
            type(self.img2img_pipe)._execution_device = property(
                lambda self_pipe: torch.device("cuda")
            )

        generator = None
        if seed >= 0:
            generator = torch.Generator(device=config.DEVICE).manual_seed(seed)

        kwargs = dict(
            image=source_image,
            prompt_embeds=pos_embeds,
            negative_prompt_embeds=neg_embeds,
            strength=strength,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
            callback_on_step_end=self._step_callback,
        )

        if self._model_type == "sdxl":
            kwargs["pooled_prompt_embeds"] = pos_pooled
            kwargs["negative_pooled_prompt_embeds"] = neg_pooled

        image = self.img2img_pipe(**kwargs).images[0]

        if needs_device_patch and config.DEVICE == "cuda":
            type(self.img2img_pipe)._execution_device = property(_orig_exec)
            self.pipe.text_encoder.to(config.DEVICE)
            if hasattr(self.pipe, "text_encoder_2") and self.pipe.text_encoder_2 is not None:
                self.pipe.text_encoder_2.to(config.DEVICE)

        return image

    def inpaint(
        self,
        source_image,
        mask_image,
        positive_prompt: str,
        negative_prompt: str = "",
        strength: float = 0.7,
        steps: int = config.DEFAULT_STEPS,
        guidance_scale: float = config.DEFAULT_GUIDANCE_SCALE,
        seed: int = config.DEFAULT_SEED,
        scheduler_name: str = "Euler",
    ):
        """Inpaint masked regions of an image. Returns a PIL Image."""
        self._interrupt = False
        self._num_steps = steps
        self.set_scheduler(scheduler_name)

        source_image = source_image.convert("RGB")
        mask_image = mask_image.convert("L")

        parsed_pos = parse_weighted_prompt(positive_prompt)
        parsed_neg = parse_weighted_prompt(negative_prompt) if negative_prompt else ""

        pos_embeds, pos_pooled = self._build_embeddings(parsed_pos)
        neg_embeds, neg_pooled = self._build_embeddings(parsed_neg if parsed_neg else "")
        pos_embeds, neg_embeds = self._pad_embeds_to_same_length(pos_embeds, neg_embeds)

        generator = None
        if seed >= 0:
            generator = torch.Generator(device=config.DEVICE).manual_seed(seed)

        kwargs = dict(
            image=source_image,
            mask_image=mask_image,
            prompt_embeds=pos_embeds,
            negative_prompt_embeds=neg_embeds,
            strength=strength,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
            callback_on_step_end=self._step_callback,
        )

        if self._model_type == "sdxl":
            kwargs["pooled_prompt_embeds"] = pos_pooled
            kwargs["negative_pooled_prompt_embeds"] = neg_pooled

        image = self.inpaint_pipe(**kwargs).images[0]
        return image

    def get_available_loras(self):
        """List compatible LoRA files available in the loras/sdxl/ directory."""
        lora_dir = config.ARCH_LORA_DIRS["SDXL / SD 1.5"]
        lora_dir.mkdir(parents=True, exist_ok=True)
        loras = []
        for f in lora_dir.iterdir():
            if f.suffix == ".safetensors" and self._check_lora_compatible(str(f)):
                loras.append(f.name)
        return sorted(loras)
