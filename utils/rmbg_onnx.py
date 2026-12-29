"""Local, CPU-only ONNX Runtime inference for BRIA RMBG-2.0."""

from functools import lru_cache
from threading import Lock

import torch
import torch.nn.functional as F


_INPUT_SIZE = (1024, 1024)
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
_SESSION_LOCK = Lock()


def load_model(path):
    # Avoid loading the same large model twice on concurrent first use.
    with _SESSION_LOCK:
        return _load_model(path)


@lru_cache(maxsize=1)
def _load_model(path):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "RMBG-2.0 requires ONNX Runtime. Run 'python -m pip install onnxruntime' "
            "with the Python that runs ComfyUI, then restart ComfyUI."
        ) from exc

    try:
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise RuntimeError(
            f"Could not load RMBG-2.0 from {path!r} with ONNX Runtime on CPU. "
            "Use BRIA's official standalone float32 onnx/model.onnx."
        ) from exc

    inputs = {item.name: item.type for item in session.get_inputs()}
    outputs = {item.name: item.type for item in session.get_outputs()}
    if inputs != {"pixel_values": "tensor(float)"} or outputs.get("alphas") != "tensor(float)":
        raise ValueError(
            "RMBG-2.0 expects float32 'pixel_values' input and 'alphas' output. "
            "Use BRIA's official float32 onnx/model.onnx."
        )
    return _RMBGModel(session)


class _RMBGModel:
    def __init__(self, session):
        self.session = session

    def encode_image(self, rgb):
        count, height, width, _ = rgb.shape
        masks = torch.empty((count, height, width), dtype=torch.float32, device="cpu")
        if count == 0:
            return masks

        # BRIA's ONNX example stretches RGB to 1024 x 1024 and normalizes
        # each channel. ComfyUI IMAGE values are already scaled to [0, 1].
        # https://huggingface.co/briaai/RMBG-2.0/discussions/10
        pixels = rgb.to(device="cpu", dtype=torch.float32).permute(0, 3, 1, 2)
        pixels = F.interpolate(
            pixels, size=_INPUT_SIZE, mode="bicubic", align_corners=False, antialias=True,
        ).clamp_(0.0, 1.0)
        mean = pixels.new_tensor(_MEAN).view(1, 3, 1, 1)
        std = pixels.new_tensor(_STD).view(1, 3, 1, 1)
        pixels = pixels.sub_(mean).div_(std).contiguous().numpy()

        # Run one image at a time even when preprocessing a chunk.
        for index in range(count):
            (alpha,) = self.session.run(["alphas"], {"pixel_values": pixels[index:index + 1]})
            alpha = torch.from_numpy(alpha)
            # Keep the spatial axes even if the singleton channel is absent.
            if alpha.ndim == 3:
                alpha = alpha.unsqueeze(1)
            if alpha.ndim != 4 or alpha.shape[:2] != (1, 1):
                raise ValueError(f"Expected a single RMBG-2.0 alpha plane, got {tuple(alpha.shape)}.")

            # The ONNX export already returns foreground probabilities.
            alpha = F.interpolate(alpha, size=(height, width), mode="bilinear", align_corners=False)
            masks[index].copy_(alpha[0, 0].clamp_(0.0, 1.0))
        return masks


def is_oom(exc):
    # ORT and PyTorch CPU allocators use different exception messages.
    error = str(exc).lower()
    return isinstance(exc, MemoryError) or any(
        message in error
        for message in (
            "out of memory",
            "not enough memory",
            "can't allocate memory",
            "failed to allocate memory",
            "bad_alloc",
        )
    )
