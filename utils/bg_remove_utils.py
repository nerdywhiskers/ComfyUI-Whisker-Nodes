from functools import lru_cache

import torch

MODEL_CHOICES = ("BiRefNet", "RMBG-2.0")
MODEL_FILENAME = "birefnet.safetensors"
RMBG_FILENAME = "rmbg-2.0.onnx"
MODEL_FOLDER = "background_removal"
DEFAULT_MASK_BATCH_SIZE = 4


@lru_cache(maxsize=1)
def _load_native_model(path):
    # ComfyUI v0.50.0 selects its safetensors reader by the path suffix.
    if not path.lower().endswith(".safetensors"):
        raise ValueError(f"BiRefNet requires a .safetensors checkpoint, got {path!r}.")

    try:
        from comfy.bg_removal_model import load
    except ImportError as exc:
        raise ImportError(
            "BiRefNet background removal requires the native loader in ComfyUI "
            "v0.50.0 or later. Update ComfyUI and its dependencies."
        ) from exc

    model = load(path)
    if model is None:
        raise RuntimeError(
            f"ComfyUI could not recognize the BiRefNet checkpoint at {path!r}. "
            f"Use the ComfyUI-compatible {MODEL_FILENAME} checkpoint."
        )
    return model


def load_model(name):
    if name not in MODEL_CHOICES:
        raise ValueError(f"Unknown background removal model {name!r}. Select BiRefNet or RMBG-2.0.")

    import folder_paths

    filename = RMBG_FILENAME if name == "RMBG-2.0" else MODEL_FILENAME
    try:
        path = folder_paths.get_full_path_or_raise(MODEL_FOLDER, filename)
    except FileNotFoundError as exc:
        source = (
            "Download BRIA's official float32 onnx/model.onnx from "
            "https://huggingface.co/briaai/RMBG-2.0 after obtaining access. "
            "Rename it to rmbg-2.0.onnx. "
            if name == "RMBG-2.0" else ""
        )
        raise FileNotFoundError(
            f"{name} weights are missing. {source}Place {filename} at "
            f"models/{MODEL_FOLDER}/{filename} or in a {MODEL_FOLDER} "
            "directory registered in extra_model_paths.yaml."
        ) from exc

    if name == "RMBG-2.0":
        from . import rmbg_onnx

        return rmbg_onnx.load_model(path)
    return _load_native_model(path)


@torch.inference_mode()
def predict_mask(image_bhwc, model_name, batch_size=None):
    """Return CPU float32 foreground alpha at the input size in BHW layout."""
    model = load_model(model_name)
    if model_name == "RMBG-2.0":
        from . import rmbg_onnx

        is_oom = rmbg_onnx.is_oom
        clear_cache = None
        memory_to_free = "system RAM"
    else:
        from comfy import model_management

        def is_oom(exc):
            return isinstance(exc, RuntimeError) and model_management.is_oom(exc)

        clear_cache = model_management.soft_empty_cache
        memory_to_free = "GPU memory"

    _, _, _, channels = image_bhwc.shape
    if channels not in (3, 4):
        raise ValueError(f"Expected IMAGE with 3 or 4 channels, got shape {tuple(image_bhwc.shape)}")

    per = max(1, int(batch_size or DEFAULT_MASK_BATCH_SIZE))
    masks = []

    def run(chunk):
        try:
            foreground = model.encode_image(chunk[..., :3])
            masks.append(foreground.to(device="cpu", dtype=torch.float32))
            return
        except Exception as exc:
            if not is_oom(exc):
                raise

        # The failed inference traceback releases its tensors before the retry.
        if clear_cache is not None:
            clear_cache()
        if len(chunk) == 1:
            raise RuntimeError(
                f"BG removal ran out of memory on a single image. Free {memory_to_free} "
                "or reduce the input size, target_frame_count, or target_resolution."
            )
        midpoint = len(chunk) // 2
        run(chunk[:midpoint])
        run(chunk[midpoint:])

    for chunk in image_bhwc.split(per):
        run(chunk)
    return torch.cat(masks, dim=0)


def mask_bbox(mask_hw, threshold=0.05):
    """
    Compute tight bounding box of non-zero region in a single (H, W) mask.
    Returns (y0, x0, y1, x1) inclusive-exclusive, or None if mask is empty.
    """
    binary = mask_hw > threshold
    if not binary.any():
        return None
    rows = binary.any(dim=1)
    cols = binary.any(dim=0)
    y0 = int(rows.float().argmax().item())
    y1 = int(len(rows) - rows.flip(0).float().argmax().item())
    x0 = int(cols.float().argmax().item())
    x1 = int(len(cols) - cols.flip(0).float().argmax().item())
    return y0, x0, y1, x1


def hex_to_rgb(hex_str):
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"Invalid hex color: {hex_str!r}")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
