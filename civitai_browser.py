# ============================================================
# civitai_browser.py
# CivitAI API client for searching and downloading models/LoRAs
# This is the ONLY module in ImaGen that makes network requests.
# ============================================================

from pathlib import Path

import requests

import config

CIVITAI_API = "https://civitai.com/api/v1"

# API key storage — outside project folder to avoid accidental commits
_KEY_DIR = Path.home() / ".imagen"
_KEY_FILE = _KEY_DIR / "civitai_key.txt"
_ENABLED_FILE = _KEY_DIR / "civitai_enabled.txt"


def get_api_key():
    """Load saved CivitAI API key, or return empty string."""
    if _KEY_FILE.exists():
        return _KEY_FILE.read_text(encoding="utf-8").strip()
    return ""


def save_api_key(key):
    """Persist CivitAI API key to ~/.imagen/civitai_key.txt."""
    _KEY_DIR.mkdir(parents=True, exist_ok=True)
    _KEY_FILE.write_text(key.strip(), encoding="utf-8")


def is_enabled():
    """Check if CivitAI integration is enabled. Enabled by default."""
    if _ENABLED_FILE.exists():
        return _ENABLED_FILE.read_text(encoding="utf-8").strip().lower() == "true"
    return True


def set_enabled(enabled):
    """Persist CivitAI enabled/disabled toggle."""
    _KEY_DIR.mkdir(parents=True, exist_ok=True)
    _ENABLED_FILE.write_text("true" if enabled else "false", encoding="utf-8")


# Base models that ImaGen actually supports.
# These correspond to CivitAI's baseModel enum values.
SUPPORTED_BASE_MODELS = [
    "All",
    "Wan",
    "WanVideo",
    "SDXL 1.0",
    "SD 1.5",
    "Pony",
    "Illustrious",
    "Flux.1 D",
]

# Content rating filter options
CONTENT_FILTERS = ["SFW Only", "NSFW Only", "Show All"]


def _parse_items(items):
    """Parse raw CivitAI API items into result dicts."""
    results = []
    for item in items:
        versions = item.get("modelVersions", [])
        first_version = versions[0] if versions else {}
        images = first_version.get("images", [])
        raw_preview = images[0]["url"] if images else None
        # Request a width-limited static image to avoid animated/video previews.
        # CivitAI CDN URLs end with /original — replace with /width=450 for a
        # static JPEG rendition that works reliably in <img> tags.
        if raw_preview and "/original" in raw_preview:
            preview_url = raw_preview.replace("/original", "/width=450")
        elif raw_preview:
            preview_url = raw_preview
        else:
            preview_url = None
        files = first_version.get("files", [])
        primary_file = files[0] if files else {}

        size_kb = primary_file.get("sizeKB", 0)
        if size_kb > 1024 * 1024:
            size_str = f"{size_kb / (1024 * 1024):.1f} GB"
        elif size_kb > 1024:
            size_str = f"{size_kb / 1024:.0f} MB"
        else:
            size_str = f"{size_kb:.0f} KB"

        # Extract trigger words and recommended settings from version metadata
        trained_words = first_version.get("trainedWords", [])
        # CivitAI stores recommended settings at version level
        rec_settings = {}
        if first_version.get("steps"):
            rec_settings["steps"] = first_version["steps"]
        if first_version.get("cfgScale"):
            rec_settings["cfg"] = first_version["cfgScale"]
        if first_version.get("clipSkip"):
            rec_settings["clip_skip"] = first_version["clipSkip"]
        # Sampler can be in the version images' meta or at version level
        if images and images[0].get("meta"):
            meta = images[0]["meta"]
            if meta.get("sampler") and "sampler" not in rec_settings:
                rec_settings["sampler"] = meta["sampler"]
            if meta.get("cfgScale") and "cfg" not in rec_settings:
                rec_settings["cfg"] = meta["cfgScale"]
            if meta.get("steps") and "steps" not in rec_settings:
                rec_settings["steps"] = meta["steps"]
            if meta.get("clipSkip") and "clip_skip" not in rec_settings:
                rec_settings["clip_skip"] = meta["clipSkip"]

        results.append({
            "id": item["id"],
            "name": item["name"],
            "type": item.get("type", "Unknown"),
            "base_model": first_version.get("baseModel", ""),
            "preview_url": preview_url,
            "version_id": first_version.get("id"),
            "version_name": first_version.get("name", ""),
            "file_size_str": size_str,
            "file_size_kb": size_kb,
            "filename": primary_file.get("name", ""),
            "download_url": primary_file.get("downloadUrl", ""),
            "description": item.get("description", ""),
            "trained_words": trained_words,
            "recommended_settings": rec_settings,
            "civitai_url": f"https://civitai.com/models/{item['id']}",
        })
    return results


def search_models(query="", model_type="All", sort="Most Downloaded", limit=20,
                  base_model="All", content_filter="Show All", cursor=None):
    """Search CivitAI models using cursor-based pagination.

    CivitAI's API sometimes returns fewer items than requested (server-side
    filtering of removed/gated models) while still providing a next cursor.
    This function makes follow-up requests to fill the page up to ``limit``.

    Args:
        query: Search text (model name, keyword, etc.)
        model_type: "All", "Checkpoint", "LORA", or "TextualInversion"
        sort: "Most Downloaded", "Highest Rated", or "Newest"
        limit: Results per page (max 100)
        base_model: "All" or a specific base model name (e.g. "SDXL 1.0", "Wan")
        content_filter: "SFW Only", "NSFW Only", or "Show All"
        cursor: Pagination cursor from previous response (None for first page)

    Returns:
        (results_list, next_cursor) tuple. next_cursor is None if no more pages.
    """
    base_params = {"sort": sort}
    if query:
        base_params["query"] = query
    if model_type and model_type != "All":
        base_params["types"] = model_type
    if base_model and base_model != "All":
        base_params["baseModels"] = base_model
    if content_filter == "SFW Only":
        base_params["nsfw"] = "false"
    elif content_filter == "NSFW Only":
        base_params["nsfw"] = "true"

    results = []
    next_cursor = cursor
    # Allow up to 3 follow-up fetches to fill the page if the API returns short
    max_fetches = 4

    for _ in range(max_fetches):
        remaining = limit - len(results)
        if remaining <= 0:
            break

        params = {**base_params, "limit": remaining}
        if next_cursor:
            params["cursor"] = next_cursor

        resp = requests.get(f"{CIVITAI_API}/models", params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        results.extend(_parse_items(data.get("items", [])))

        metadata = data.get("metadata", {})
        next_cursor = metadata.get("nextCursor")

        # Stop if no more pages or we already have enough
        if not next_cursor or len(results) >= limit:
            break

    # Trim to exact limit in case we slightly overshot
    if len(results) > limit:
        results = results[:limit]

    return results, next_cursor


def save_lora_metadata(dest_dir, filename, metadata):
    """Save a JSON sidecar alongside a downloaded LoRA file.

    Args:
        dest_dir: Directory where the LoRA was saved
        filename: The LoRA filename (e.g. "my_lora.safetensors")
        metadata: Dict with keys like trained_words, recommended_settings, civitai_url
    """
    import json
    sidecar_name = Path(filename).stem + ".json"
    sidecar_path = Path(dest_dir) / sidecar_name
    sidecar_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def get_download_dir(model_type, base_model=""):
    """Return the correct destination directory for a model type and base model.

    Routes downloads to the appropriate architecture subdirectory based on the
    CivitAI base model identifier (e.g. "Pony", "Illustrious", "Flux.1 D").
    """
    # Map CivitAI base model names to architecture directory keys
    _BASE_MODEL_TO_ARCH = {
        "Pony": "Pony",
        "Illustrious": "Illustrious",
        "Flux.1 D": "Flux",
        "Flux.1 S": "Flux",
    }
    arch = _BASE_MODEL_TO_ARCH.get(base_model)

    if model_type == "LORA":
        if arch:
            return config.ARCH_LORA_DIRS[arch]
        # Default to SDXL/SD1.5 lora dir for unknown architectures
        return config.ARCH_LORA_DIRS["SDXL / SD 1.5"]
    # Checkpoints and everything else
    if arch:
        return config.ARCH_MODEL_DIRS[arch]
    # Default to SDXL/SD1.5 model dir for unknown architectures
    return config.ARCH_MODEL_DIRS["SDXL / SD 1.5"]


def download_model(download_url, dest_dir, filename, api_key=None, progress_callback=None):
    """Stream-download a model file to the destination directory.

    Args:
        download_url: CivitAI download URL
        dest_dir: Target directory (models/ or loras/)
        filename: Filename to save as
        api_key: Optional CivitAI API key for restricted downloads
        progress_callback: Optional callable(status_string)

    Returns:
        Path to downloaded file on success, or raises on failure.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / filename

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if progress_callback:
        progress_callback(f"Connecting to CivitAI...")

    try:
        resp = requests.get(download_url, headers=headers, stream=True, timeout=30)
    except requests.exceptions.Timeout:
        raise RuntimeError(
            "Connection to CivitAI timed out after 30s. CivitAI may be slow/unreachable "
            "right now, or a firewall/proxy is blocking the request. Try again shortly."
        )
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(
            f"Could not connect to CivitAI ({e.__class__.__name__}). Check your internet "
            "connection; if this persists, CivitAI itself may be down."
        )

    if resp.status_code == 401:
        raise RuntimeError(
            "CivitAI rejected this download (401 Unauthorized). This usually means the "
            "file is gated behind a logged-in account with mature-content browsing enabled "
            "(Account Settings > Content on civitai.com), not a missing/invalid API key. "
            "Log in and enable that setting on civitai.com, then retry."
        )
    if resp.status_code == 403:
        raise RuntimeError(
            "CivitAI rejected this download (403 Forbidden). The model may be restricted "
            "by its creator (early access, paid, or download-disabled)."
        )
    if resp.status_code == 404:
        raise RuntimeError(
            "CivitAI returned 404 Not Found for this download URL. The model version may "
            "have been removed or the URL is malformed."
        )
    if resp.status_code == 429:
        raise RuntimeError(
            "CivitAI rate-limited this request (429 Too Many Requests). Wait a bit before "
            "retrying."
        )
    if resp.status_code >= 500:
        raise RuntimeError(
            f"CivitAI server error ({resp.status_code}). This is on CivitAI's end — retry "
            "later."
        )
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    downloaded = 0

    with open(dest_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):  # 8MB chunks
            f.write(chunk)
            downloaded += len(chunk)
            if progress_callback and total > 0:
                pct = downloaded / total * 100
                size_gb = downloaded / (1024 ** 3)
                total_gb = total / (1024 ** 3)
                progress_callback(
                    f"Downloading... {pct:.0f}% ({size_gb:.2f} / {total_gb:.2f} GB)"
                )

    if progress_callback:
        progress_callback(f"Downloaded: {filename}")

    return str(dest_path)
