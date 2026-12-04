"""VRAM-safe video generation: single-pass diffusion + chunked VAE decode."""

import gc
import torch


def _flush_vram():
    """Aggressively reclaim GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _decode_latents_chunked(video_generator, latents, vae_batch_frames=8,
                            progress_callback=None):
    """Decode latents through the VAE in small temporal batches (lower vae_batch_frames = less VRAM, slower); dispatches to the WAN or AnimateDiff decode path matching video_generator's type (CogVideoX never reaches here — it's fully handled by generate_video_chunked()'s own early-return branch)."""
    vae = video_generator.pipe.vae

    if _is_animatediff_generator(video_generator):
        return _decode_animatediff_chunked(
            video_generator, latents, vae, vae_batch_frames, progress_callback
        )
    return _decode_wan_chunked(
        video_generator, latents, vae, vae_batch_frames, progress_callback
    )


def _decode_wan_chunked(video_generator, latents, vae, vae_batch_frames,
                        progress_callback, vae_overlap_frames=2):
    """Chunked VAE decode for WAN's 3D causal decoder (latent shape [batch, channels, temporal_frames, height, width], 4x temporal compression). Each chunk after the first borrows `vae_overlap_frames` of temporal context from the previous chunk and trims the corresponding extra output frames, since the decoder's temporal convolutions need preceding context to avoid a brightness/color discontinuity at chunk boundaries."""
    latents = latents.to(vae.dtype)

    latents_mean = (
        torch.tensor(vae.config.latents_mean)
        .view(1, vae.config.z_dim, 1, 1, 1)
        .to(latents.device, latents.dtype)
    )
    latents_std = (
        1.0 / torch.tensor(vae.config.latents_std)
        .view(1, vae.config.z_dim, 1, 1, 1)
        .to(latents.device, latents.dtype)
    )
    latents = latents / latents_std + latents_mean

    num_latent_frames = latents.shape[2]
    print(f"[video_chunker] WAN latent shape: {latents.shape}, "
          f"num_latent_frames={num_latent_frames}")
    all_frames = []
    num_batches = (num_latent_frames + vae_batch_frames - 1) // vae_batch_frames

    for batch_idx in range(num_batches):
        start = batch_idx * vae_batch_frames
        end = min(start + vae_batch_frames, num_latent_frames)

        # First chunk has nothing to borrow from, so it decodes with no overlap/trim.
        overlap = min(vae_overlap_frames, start)
        decode_start = start - overlap

        if progress_callback:
            progress_callback(
                f"Decoding VAE batch {batch_idx + 1}/{num_batches} "
                f"(latent frames {start}-{end - 1})"
            )

        latent_slice = latents[:, :, decode_start:end, :, :]

        with torch.inference_mode():
            video_slice = vae.decode(latent_slice, return_dict=False)[0]

        frames_batch = video_generator.pipe.video_processor.postprocess_video(
            video_slice, output_type="pil"
        )
        if frames_batch and isinstance(frames_batch[0], list):
            frames_batch = frames_batch[0]

        if overlap:
            # Drop the video frames expanded from the borrowed overlap latents, keeping only [start:end].
            frames_per_latent = len(frames_batch) / (end - decode_start)
            drop = round(overlap * frames_per_latent)
            frames_batch = frames_batch[drop:]

        all_frames.extend(frames_batch)

        del latent_slice, video_slice, frames_batch
        # empty_cache per-batch for OOM safety; gc.collect() is deferred to after all batches since it's expensive (~50-100ms).
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gc.collect()
    print(f"[video_chunker] WAN decoded {len(all_frames)} PIL frames from "
          f"{num_latent_frames} latent temporal frames")
    return all_frames


def _decode_animatediff_chunked(video_generator, latents, vae, vae_batch_frames,
                                progress_callback):
    """Chunked VAE decode for AnimateDiff's standard 2D SD 1.5 decoder — latents [batch, channels, num_frames, height, width] are reshaped to [batch*num_frames, channels, height, width] and decoded in frame-dimension chunks to limit VRAM."""
    from PIL import Image
    import numpy as np

    latents = 1 / vae.config.scaling_factor * latents

    batch_size, channels, num_frames, height, width = latents.shape
    all_frames = []
    num_batches = (num_frames + vae_batch_frames - 1) // vae_batch_frames

    for batch_idx in range(num_batches):
        start = batch_idx * vae_batch_frames
        end = min(start + vae_batch_frames, num_frames)
        batch_count = end - start

        if progress_callback:
            progress_callback(
                f"Decoding VAE batch {batch_idx + 1}/{num_batches} "
                f"(frames {start}-{end - 1})"
            )

        latent_slice = latents[:, :, start:end, :, :]
        latent_2d = latent_slice.permute(0, 2, 1, 3, 4).reshape(
            batch_size * batch_count, channels, height, width
        )

        with torch.inference_mode():
            decoded = vae.decode(latent_2d, return_dict=False)[0]

        # [-1,1] -> [0,255] uint8 and [batch,3,H,W] -> [batch,H,W,3] on GPU first, so only one .cpu() transfer is needed.
        decoded = ((decoded + 1) * 0.5).clamp_(0, 1)
        frames_np = (decoded.permute(0, 2, 3, 1).mul_(255)
                     .to(torch.uint8).cpu().numpy())
        for i in range(frames_np.shape[0]):
            all_frames.append(Image.fromarray(frames_np[i]))

        del latent_slice, latent_2d, decoded, frames_np

    _flush_vram()  # single flush after all batches avoids per-batch CUDA stalls
    return all_frames


def _is_animatediff_generator(video_generator):
    """Check if this is an AnimateDiffGenerator."""
    return type(video_generator).__name__ == "AnimateDiffGenerator"


def _is_cogvideox_generator(video_generator):
    """Check if this is a CogVideoXGenerator."""
    return type(video_generator).__name__ == "CogVideoXGenerator"


def _is_wan_i2v_generator(video_generator):
    """Check if this is a WanI2VGenerator."""
    return type(video_generator).__name__ == "WanI2VGenerator"


def _is_wan_flf2v_generator(video_generator):
    """Check if this is a WanFLF2VGenerator."""
    return type(video_generator).__name__ == "WanFLF2VGenerator"


def _is_wan_moe_generator(video_generator):
    """Check if this is a WanMoEGenerator — used in generate_video_chunked() to route the `resolution` kwarg; decode still uses the generic WAN path since VAE decode doesn't depend on resolution."""
    return type(video_generator).__name__ == "WanMoEGenerator"


def generate_video_chunked(
    video_generator,
    positive_prompt,
    negative_prompt,
    num_frames_total,
    num_inference_steps,
    guidance_scale,
    seed,
    scheduler_name,
    progress_callback=None,
    source_image=None,  # AnimateDiff / WAN I2V / FLF2V conditioning image
    controlnet_conditioning_scale=1.0,  # AnimateDiff-specific
    last_image=None,  # WAN FLF2V-specific: last-frame conditioning image
    resolution="480p",  # WAN MoE-specific ("480p" or "720p"); ignored by other generators
    vae_batch_frames=8,  # VAE decode batch size, in temporal frames
):
    """VRAM-safe video generation: a single diffusion pass over all frames (for temporal coherence), then chunked VAE decode to keep peak VRAM within budget, with aggressive memory reclamation between stages."""

    is_animatediff = _is_animatediff_generator(video_generator)
    is_cogvideox = _is_cogvideox_generator(video_generator)
    is_wan_i2v = _is_wan_i2v_generator(video_generator)
    is_wan_flf2v = _is_wan_flf2v_generator(video_generator)
    is_wan_moe = _is_wan_moe_generator(video_generator)

    # CogVideoX's 3D causal VAE can't be temporally chunked, so its pipeline handles diffusion + VAE decode together internally.
    if is_cogvideox:
        if progress_callback:
            mode_label = "Img2Vid" if source_image else "T2V"
            progress_callback(f"Running CogVideoX {mode_label} ({num_frames_total} frames)...")

        if source_image is not None:
            frames = video_generator.img2vid(
                source_image=source_image,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                num_frames=num_frames_total,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                scheduler_name=scheduler_name,
                progress_callback=progress_callback,
            )
        else:
            frames = video_generator.generate_latents(
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                num_frames=num_frames_total,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                scheduler_name=scheduler_name,
                progress_callback=progress_callback,
            )

        if video_generator.was_interrupted or frames is None:
            if progress_callback:
                progress_callback("Generation interrupted.")
            _flush_vram()
            return None

        if progress_callback:
            progress_callback(f"Done — {len(frames)} frames ready for export.")
        _flush_vram()
        return frames

    # Stage 1: single-pass diffusion for full temporal coherence.
    if progress_callback:
        progress_callback(f"Running diffusion ({num_frames_total} frames)...")

    with torch.inference_mode():
        if is_animatediff:
            latents = video_generator.generate_latents(
                source_image=source_image,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                num_frames=num_frames_total,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                controlnet_conditioning_scale=controlnet_conditioning_scale,
                seed=seed,
                scheduler_name=scheduler_name,
            )
        elif is_wan_flf2v:
            latents = video_generator.generate_latents(
                source_image=source_image,
                last_image=last_image,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                num_frames=num_frames_total,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                scheduler_name=scheduler_name,
            )
        elif is_wan_i2v:
            latents = video_generator.generate_latents(
                source_image=source_image,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                num_frames=num_frames_total,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                scheduler_name=scheduler_name,
            )
        elif is_wan_moe:
            latents = video_generator.generate_latents(
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                num_frames=num_frames_total,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                scheduler_name=scheduler_name,
                resolution=resolution,
            )
        else:
            latents = video_generator.generate_latents(
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                num_frames=num_frames_total,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                scheduler_name=scheduler_name,
            )

    if video_generator.was_interrupted or latents is None:
        if progress_callback:
            progress_callback("Generation interrupted.")
        _flush_vram()
        return None

    # Stage 2: post-diffusion cleanup, freeing everything except the latent tensor and VAE.
    if progress_callback:
        progress_callback("Freeing diffusion memory before VAE decode...")

    # Only generators that define _offload_for_decode() need an explicit pre-decode offload (enable_model_cpu_offload()'s hook chain doesn't reach the VAE on its own).
    if hasattr(video_generator, '_offload_for_decode'):
        video_generator._offload_for_decode()
    _flush_vram()

    # Stage 3: chunked VAE decode, small batches to stay in VRAM budget.
    if progress_callback:
        progress_callback("Starting chunked VAE decode...")

    frames = _decode_latents_chunked(
        video_generator, latents,
        vae_batch_frames=vae_batch_frames,
        progress_callback=progress_callback,
    )

    # Stage 4: final cleanup, free latents and VAE caches.
    del latents
    _flush_vram()

    if progress_callback:
        progress_callback(f"Done — {len(frames)} frames decoded.")

    return frames
