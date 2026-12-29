"""Exercise the RMBG-2.0 adapter in real ONNX Runtime with a generated graph."""

import sys
from types import SimpleNamespace

import onnx
import pytest
import torch
import torch.nn.functional as F
from onnx import TensorProto, helper

from whisker_nodes import NODE_CLASS_MAPPINGS
from whisker_nodes.utils import bg_remove_utils, rmbg_onnx


@pytest.fixture
def extra_model_path(monkeypatch, tmp_path):
    path = tmp_path / "extra-models" / "rmbg-2.0.onnx"
    path.parent.mkdir()

    def resolve(category, filename):
        assert (category, filename) == ("background_removal", path.name)
        return str(path)

    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_full_path_or_raise=resolve))
    for module in ("comfy", "transformers", "huggingface_hub"):
        monkeypatch.setitem(sys.modules, module, None)
    yield path
    rmbg_onnx._load_model.cache_clear()


@pytest.fixture
def synthetic_model(extra_model_path):
    # Sample four corners after RGB preprocessing, then turn a weighted sum
    # of the three normalized channels into foreground probabilities.
    def int_pair(name, values):
        return helper.make_tensor(name, TensorProto.INT64, [2], values)

    weights = helper.make_tensor("weights", TensorProto.FLOAT, [1, 3, 1, 1], [0.25, -0.5, 0.75])
    graph = helper.make_graph(
        [
            helper.make_node("Slice", ["pixel_values", "starts", "ends", "axes", "steps"], ["corners"]),
            helper.make_node("Conv", ["corners", "weights"], ["logits"]),
            helper.make_node("Sigmoid", ["logits"], ["alphas"]),
        ],
        "synthetic_foreground_probabilities",
        [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 1024, 1024])],
        [helper.make_tensor_value_info("alphas", TensorProto.FLOAT, [1, 1, 2, 2])],
        initializer=[
            int_pair("starts", [0, 0]),
            int_pair("ends", [1024, 1024]),
            int_pair("axes", [2, 3]),
            int_pair("steps", [1023, 1023]),
            weights,
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.save(model, extra_model_path)
    return extra_model_path


def test_rmbg_preprocesses_rgb_and_restores_probabilities(synthetic_model, monkeypatch):
    backend = bg_remove_utils.load_model("RMBG-2.0")
    assert backend.session.get_providers() == ["CPUExecutionProvider"]
    assert bg_remove_utils.load_model("RMBG-2.0") is backend
    seen_chunks = []
    encode_image = backend.encode_image

    def encode_chunk(chunk):
        seen_chunks.append(len(chunk))
        return encode_image(chunk)

    monkeypatch.setattr(backend, "encode_image", encode_chunk)
    rgba_corners = torch.linspace(0.05, 0.95, 5 * 2 * 2 * 4, dtype=torch.float64).view(5, 2, 2, 4)
    # Keep two or more equal pixels at each edge so bicubic interpolation
    # at the corner preserves the fixture's known RGB values.
    frames = rgba_corners.repeat_interleave(3, dim=1).repeat_interleave(4, dim=2)[:, :5, :7]
    actual = bg_remove_utils.predict_mask(frames, "RMBG-2.0", batch_size=2)

    corners = rgba_corners[..., :3].float()
    means = torch.tensor([0.485, 0.456, 0.406])
    deviations = torch.tensor([0.229, 0.224, 0.225])
    normalized = (corners - means) / deviations
    probabilities = (normalized * torch.tensor([0.25, -0.5, 0.75])).sum(dim=-1).sigmoid()
    expected = F.interpolate(probabilities.unsqueeze(1), size=(5, 7), mode="bilinear", align_corners=False)
    assert seen_chunks == [2, 2, 1]
    assert actual.shape == (5, 5, 7)
    assert actual.device.type == "cpu" and actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected[:, 0], atol=1e-5, rtol=1e-5)


def test_rmbg_runs_through_both_nodes(synthetic_model):
    rgba = torch.tensor([0.485, 0.456, 0.406, 0.4]).expand(2, 3, 5, 4)
    compose = NODE_CLASS_MAPPINGS["bg_remove_compose"]()
    image, mask = compose.compose(
        rgba, "RMBG-2.0", 5, 3, "alpha", "#fff", "top-left", False, 1.0, 0, 0, 0, 0, 0,
    )
    assert image.shape == (2, 3, 5, 4)
    torch.testing.assert_close(image[..., 3], mask, atol=0, rtol=0)
    torch.testing.assert_close(mask, torch.full((2, 3, 5), 0.2))

    sprite_sheet = NODE_CLASS_MAPPINGS["sprite_sheet"]()
    for mode in ("per-frame", "whole-sheet"):
        image, mask = sprite_sheet.generate(
            rgba, 2, 0, -1, 2, 1, 20, mode, "RMBG-2.0", 0, 0, 0, 0, batch_size=1,
        )
        assert image.shape == (1, 6, 20, 4)
        torch.testing.assert_close(image[..., 3], mask, atol=0, rtol=0)
        torch.testing.assert_close(mask, torch.full((1, 6, 20), 0.2))


def test_rmbg_missing_onnxruntime_explains_installation(extra_model_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ImportError, match="python -m pip install onnxruntime"):
        bg_remove_utils.load_model("RMBG-2.0")


@pytest.mark.parametrize("error", [
    "Failed to allocate memory for requested buffer",
    "DefaultCPUAllocator: not enough memory",
])
def test_rmbg_retries_cpu_allocation_failures_in_order(monkeypatch, error):
    attempts = []

    def encode_image(rgb):
        attempts.append(len(rgb))
        if len(rgb) > 2:
            raise RuntimeError(error)
        return rgb[..., 0]

    monkeypatch.setattr(bg_remove_utils, "load_model", lambda _: SimpleNamespace(encode_image=encode_image))
    frames = torch.rand(5, 3, 7, 3)
    mask = bg_remove_utils.predict_mask(frames, "RMBG-2.0", batch_size=4)
    assert attempts == [4, 2, 2, 1]
    torch.testing.assert_close(mask, frames[..., 0])
