# Backend logic for the Preview Files tab.

from datetime import datetime
from pathlib import Path


def _human_size(size_bytes):
    """Convert bytes to human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def generate_video_thumbnail(video_path, thumbs_dir):
    """Extract first frame of MP4 as a thumbnail PNG, cached in thumbs_dir. Returns Path or None on failure."""
    video_path = Path(video_path)
    thumbs_dir = Path(thumbs_dir)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    thumb_path = thumbs_dir / f"{video_path.stem}_thumb.png"

    if thumb_path.exists():
        if thumb_path.stat().st_mtime >= video_path.stat().st_mtime:
            return thumb_path

    try:
        import imageio
        reader = imageio.get_reader(str(video_path))
        frame = reader.get_data(0)
        reader.close()

        from PIL import Image
        img = Image.fromarray(frame)
        img.save(str(thumb_path), "PNG")
        return thumb_path
    except Exception:
        return None


def list_output_files(output_dir, filter_type="All", sort_order="Newest First"):
    """Scan output_dir and return (gallery_items, file_paths, status_string); gallery_items are (path, caption) tuples, paths parallel in both lists."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir = output_dir / ".thumbs"

    files = []
    for f in output_dir.iterdir():
        if not f.is_file():
            continue
        ext = f.suffix.lower()
        if filter_type == "Images" and ext != ".png":
            continue
        if filter_type == "Videos" and ext != ".mp4":
            continue
        if ext in (".png", ".mp4"):
            files.append(f)

    if sort_order == "Newest First":
        files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    elif sort_order == "Oldest First":
        files.sort(key=lambda f: f.stat().st_mtime)
    elif sort_order == "Name A-Z":
        files.sort(key=lambda f: f.name.lower())

    gallery_items = []
    file_paths = []
    total_size = 0

    for f in files:
        size = f.stat().st_size
        total_size += size
        caption = f"{f.name}\n{_human_size(size)}"

        if f.suffix.lower() == ".mp4":
            thumb = generate_video_thumbnail(f, thumbs_dir)
            if thumb is None:
                continue  # skip files whose video thumbnail extraction failed
            gallery_items.append((str(thumb), caption))
        else:
            gallery_items.append((str(f), caption))

        file_paths.append(str(f))

    status = _build_status(len(files), total_size)
    return gallery_items, file_paths, status


def _build_status(count, total_bytes):
    """Build a status summary string."""
    if count == 0:
        return "No output files yet"
    size_str = _human_size(total_bytes)
    return f"{count} file{'s' if count != 1 else ''} ({size_str} total)"


def get_file_info(file_path):
    """Return a formatted info string for a file."""
    f = Path(file_path)
    if not f.exists():
        return "File not found"

    stat = f.stat()
    size = _human_size(stat.st_size)
    modified = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    file_type = "Image (PNG)" if f.suffix.lower() == ".png" else "Video (MP4)"

    return f"{f.name}  |  {file_type}  |  {size}  |  Modified: {modified}"


def delete_files(file_paths, thumbs_dir=None):
    """Delete files from disk, including cached thumbnails. Returns (deleted_count, failed_count)."""
    deleted = 0
    failed = 0

    for path_str in file_paths:
        f = Path(path_str)
        try:
            if f.exists():
                f.unlink()
                deleted += 1

                if thumbs_dir:
                    thumb = Path(thumbs_dir) / f"{f.stem}_thumb.png"
                    thumb.unlink(missing_ok=True)
            else:
                failed += 1
        except OSError:
            failed += 1

    return deleted, failed
