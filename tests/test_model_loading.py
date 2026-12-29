"""Exercise the Whisker entry points with the native ComfyUI API contract."""
import sys
import types
import weakref

import pytest
import torch

from whisker_nodes import NODE_CLASS_MAPPINGS
from whisker_nodes.utils import bg_remove_utils


@pytest.fixture
def native(monkeypatch, tmp_path):
    # v0.50.0 takes BHWC RGB and returns foreground coverage at source size.
    class NativeModel:
        def encode_image(self, image, image_size=None):
            assert image_size in (None, 1024)
            assert torch.is_inference_mode_enabled()
            assert image.shape[-1] == 3
            chunks.append(image.clone())
            return image[..., 0].to(torch.float64)

    extra_path = tmp_path / "extra-models" / "birefnet.safetensors"
    lookups, loaded, chunks, cache_clears = [], [], [], []
    model = NativeModel()

    def resolve(category, filename):
        lookups.append((category, filename))
        assert category == "background_removal"
        assert filename == "birefnet.safetensors"
        return str(extra_path)

    def load(path):
        loaded.append(path)
        return model

    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    manager = types.ModuleType("comfy.model_management")
    manager.is_oom = lambda error: isinstance(error, torch.cuda.OutOfMemoryError)
    manager.soft_empty_cache = lambda: cache_clears.append(True)
    comfy.model_management = manager
    bg_model = types.ModuleType("comfy.bg_removal_model")
    bg_model.load = load
    comfy.bg_removal_model = bg_model
    registry = types.ModuleType("folder_paths")
    registry.get_full_path_or_raise = resolve
    modules = {
        "folder_paths": registry,
        "comfy": comfy,
        "comfy.bg_removal_model": bg_model,
        "comfy.model_management": manager,
        "onnxruntime": None,
        "transformers": None,
        "huggingface_hub": None,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return types.SimpleNamespace(
        registry=registry, bg_model=bg_model, model=model, path=extra_path,
        lookups=lookups, loaded=loaded, chunks=chunks, cache_clears=cache_clears,
    )


def compose(image, model="BiRefNet"):
    return NODE_CLASS_MAPPINGS["bg_remove_compose"]().compose(
        image, model, 7, 5, "alpha", "#fff", "top-left", False, 1.0, 0, 0, 0, 0, 0,
    )


def sprite_sheet(frames, mode, model="BiRefNet", batch_size=2):
    return NODE_CLASS_MAPPINGS["sprite_sheet"]().generate(
        frames, 3, 0, -1, 3, 1, 0, mode, model, 0, 0, 0, 0,
        position="top-left", batch_size=batch_size,
    )


def test_registry_returns_local_path_and_native_model_is_reused(native):
    frames = torch.rand(5, 3, 7, 4)
    mask = bg_remove_utils.predict_mask(frames, "BiRefNet", batch_size=2)

    assert native.lookups == [("background_removal", "birefnet.safetensors")]
    assert native.loaded == [str(native.path)]
    assert [len(chunk) for chunk in native.chunks] == [2, 2, 1]
    torch.testing.assert_close(torch.cat(native.chunks), frames[..., :3])
    # The native mask is already foreground alpha in [0, 1].
    torch.testing.assert_close(mask, frames[..., 0])
    assert mask.device.type == "cpu"
    assert bg_remove_utils.load_model("BiRefNet") is native.model
    assert native.loaded == [str(native.path)]
    assert native.cache_clears == []


def test_missing_checkpoint_explains_where_to_put_it(native, monkeypatch):
    def missing(*_args):
        raise FileNotFoundError("No model")

    monkeypatch.setattr(native.registry, "get_full_path_or_raise", missing)
    with pytest.raises(FileNotFoundError, match=r"models/background_removal/birefnet\.safetensors"):
        bg_remove_utils.load_model("BiRefNet")
    assert not native.loaded


@pytest.mark.parametrize("suffix", [".bin", ".pt", ".sft", ".safetensors.index.json"])
def test_rejects_other_formats_before_native_load(native, monkeypatch, suffix):
    monkeypatch.setattr(
        native.registry, "get_full_path_or_raise",
        lambda *_args: str(native.path.with_suffix(suffix)),
    )
    with pytest.raises(ValueError, match=r"\.safetensors"):
        bg_remove_utils.load_model("BiRefNet")
    assert not native.loaded


def test_native_rejection_explains_expected_checkpoint(native, monkeypatch):
    monkeypatch.setattr(native.bg_model, "load", lambda _path: None)
    with pytest.raises(RuntimeError, match=r"BiRefNet.*birefnet\.safetensors"):
        bg_remove_utils.load_model("BiRefNet")


def test_missing_native_comfyui_error(native, monkeypatch):
    monkeypatch.setitem(sys.modules, "comfy.bg_removal_model", None)
    with pytest.raises(ImportError, match=r"ComfyUI.*0\.50\.0"):
        bg_remove_utils.load_model("BiRefNet")


@pytest.mark.parametrize("node", ["compose", "per-frame", "whole-sheet"])
def test_missing_rmbg_file_explains_setup(node, monkeypatch):
    def resolve(category, filename):
        assert (category, filename) == ("background_removal", "rmbg-2.0.onnx")
        raise FileNotFoundError(filename)

    registry = types.ModuleType("folder_paths")
    registry.get_full_path_or_raise = resolve
    monkeypatch.setitem(sys.modules, "folder_paths", registry)
    monkeypatch.setitem(sys.modules, "comfy", None)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    frames = torch.ones(1, 5, 7, 3)
    with pytest.raises(FileNotFoundError, match=r"onnx/model\.onnx.*models/background_removal/rmbg-2\.0\.onnx"):
        if node == "compose":
            compose(frames, "RMBG-2.0")
        else:
            sprite_sheet(frames, node, "RMBG-2.0")


def test_sprite_sheet_none_ignores_saved_model_and_uses_input_alpha(monkeypatch):
    for name in ("folder_paths", "comfy", "comfy.bg_removal_model", "onnxruntime", "transformers"):
        monkeypatch.setitem(sys.modules, name, None)
    frames = torch.ones(3, 5, 7, 4)
    frames[..., 3] = 0.4
    image, mask = sprite_sheet(frames, "none", "RMBG-2.0")
    assert image.shape == (1, 5, 21, 4)
    torch.testing.assert_close(image[..., 3], mask)
    torch.testing.assert_close(mask, torch.full((1, 5, 21), 0.4))


def test_compose_keeps_native_foreground_and_existing_alpha(native):
    image = torch.ones(1, 5, 7, 4)
    image[..., 0] = 0
    image[:, 1:3, 3:6, 0] = 0.8
    image[..., 3] = 0.5
    output, mask = compose(image)
    expected = torch.zeros(1, 5, 7)
    expected[:, :2, :3] = 0.4
    torch.testing.assert_close(mask, expected)
    torch.testing.assert_close(output[..., 3], expected)


@pytest.mark.parametrize("mode,expected_chunks", [("per-frame", [2, 1]), ("whole-sheet", [1])])
def test_sprite_sheet_keeps_native_foreground_and_existing_alpha(native, mode, expected_chunks):
    frames = torch.ones(3, 5, 7, 4)
    frames[..., 0] = 0
    frames[:, :2, :3, 0] = 0.8
    frames[..., 3] = 0.5
    image, mask = sprite_sheet(frames, mode)
    expected = (frames[..., 0] * frames[..., 3]).transpose(0, 1).reshape(1, 5, 21)
    torch.testing.assert_close(mask, expected)
    torch.testing.assert_close(image[..., 3], expected)
    assert [len(chunk) for chunk in native.chunks] == expected_chunks


def test_oom_retry_frees_failed_pass_and_keeps_order(native, monkeypatch):
    failed = []
    encode = native.model.encode_image

    def run(image):
        assert all(ref() is None for ref in failed)
        if len(image) > 1:
            activation = image.clone()
            failed.append(weakref.ref(activation))
            raise torch.cuda.OutOfMemoryError("allocation failed")
        return encode(image)

    monkeypatch.setattr(native.model, "encode_image", run)
    frames = torch.linspace(0, 1, 5).view(5, 1, 1, 1).expand(5, 8, 8, 3)
    mask = bg_remove_utils.predict_mask(frames, "BiRefNet", batch_size=4)
    assert len(native.cache_clears) == len(failed) == 3
    torch.testing.assert_close(mask, frames[..., 0])


def test_oom_on_single_frame_gives_guidance(native, monkeypatch):
    def run(_image):
        raise torch.cuda.OutOfMemoryError("allocation failed")

    monkeypatch.setattr(native.model, "encode_image", run)
    with pytest.raises(RuntimeError, match=r"target_frame_count"):
        bg_remove_utils.predict_mask(torch.rand(2, 8, 8, 3), "BiRefNet")


def test_non_oom_passes_through_without_retry(native, monkeypatch):
    def run(_image):
        raise RuntimeError("model failed")

    monkeypatch.setattr(native.model, "encode_image", run)
    with pytest.raises(RuntimeError, match=r"^model failed$"):
        bg_remove_utils.predict_mask(torch.rand(2, 8, 8, 3), "BiRefNet")
    assert not native.cache_clears
