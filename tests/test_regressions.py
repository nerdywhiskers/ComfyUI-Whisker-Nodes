"""Regression tests for bugs found in review."""
import json
import pathlib
import random
import weakref

import pytest
import torch

from whisker_nodes import NODE_CLASS_MAPPINGS
from whisker_nodes.nodes import bg_remove, sprite_sheet
from whisker_nodes.utils import bg_remove_utils

REPO = pathlib.Path(__file__).resolve().parent.parent

GRID = dict(
    grid_width=8, grid_height=8, output_resolution=512, min_cube_size=1.0, max_cube_size=1.0,
    first_col_start_row=0, first_col_end_row=7, last_col_start_row=0, last_col_end_row=7,
    min_col_gap=1, max_col_gap=1, min_row_gap=1, max_row_gap=1, density=1.0,
    first_last_density_toggle="disabled", seed=1,
)


def grid(**overrides):
    node = NODE_CLASS_MAPPINGS["RandomCubeGrid"]()
    image, coords = node.generate_grid(**{**GRID, **overrides})
    return image, json.loads(coords)


@pytest.mark.parametrize("cls", set(NODE_CLASS_MAPPINGS.values()))
def test_every_node_has_a_description(cls):
    # The registry's per-node descriptions come from this attribute.
    assert cls.DESCRIPTION


def test_full_size_cubes_reach_last_row_and_column():
    image, coords = grid()
    assert len(coords) == 64
    assert image.min() == 1


def test_grid_extreme_settings():
    grid(min_col_gap=5, max_col_gap=3, min_row_gap=5, max_row_gap=3)
    image, _ = grid(grid_width=100, grid_height=1, output_resolution=64)
    assert min(image.shape) >= 1
    image, coords = grid(grid_width=100, grid_height=100, min_cube_size=0.1, max_cube_size=0.1)
    assert coords and image[..., 0].sum() == len(coords)


def test_grid_seed_handling():
    cls = NODE_CLASS_MAPPINGS["RandomCubeGrid"]
    assert cls.IS_CHANGED(**{**GRID, "seed": -1}) != cls.IS_CHANGED(**{**GRID, "seed": -1})
    assert cls.IS_CHANGED(**GRID) == cls.IS_CHANGED(**GRID)
    state = random.getstate()
    grid()
    assert random.getstate() == state


def test_offset_by_full_size_has_no_seam():
    node = NODE_CLASS_MAPPINGS["offset_image"]()
    image = torch.rand(1, 32, 32, 3)
    shifted, mask = node.offset_image(image, 32, -32, 10, 0.0)
    assert torch.equal(shifted, image) and not mask.any()
    _, mask = node.offset_image(image, 8, 0, 4, 0.0)
    assert mask[0, 0].nonzero().flatten().tolist() == [6, 7, 8, 9]


def test_bg_remove_crops_to_incoming_alpha(monkeypatch):
    monkeypatch.setattr(bg_remove, "predict_mask", lambda image, _model: torch.ones(image.shape[:3]))
    image = torch.ones(1, 20, 20, 4)
    image[..., 3] = 0
    image[:, 0:4, 0:4, 3] = 1
    _, mask = bg_remove.BGRemoveCompose().compose(
        image, "BiRefNet", 20, 20, "alpha", "#fff", "middle-center", False, 1.0, 0, 0, 0, 0, 0
    )
    points = mask[0].nonzero()
    assert points.min(0).values.tolist() == [8, 8] and points.max(0).values.tolist() == [11, 11]


class FakeModel(torch.nn.Module):
    """Raises OOM above max_batch and records whether failed tensors were freed."""

    def __init__(self, max_batch):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.max_batch = max_batch
        self.failed = []

    def forward(self, x):
        assert all(ref() is None for ref in self.failed), "failed pass still held during retry"
        if x.shape[0] > self.max_batch:
            activation = x * 2
            self.failed.append(weakref.ref(activation))
            raise RuntimeError("CUDA out of memory")
        return [x[:, :1]]


def test_oom_retry_frees_failed_pass_and_keeps_order(monkeypatch):
    model = FakeModel(max_batch=1)
    monkeypatch.setitem(bg_remove_utils.MODEL_CACHE, "BiRefNet", model)
    frames = torch.linspace(0, 1, 5).view(5, 1, 1, 1).expand(5, 8, 8, 3)
    mask = bg_remove_utils.predict_mask(frames, "BiRefNet", batch_size=4)
    assert model.failed
    levels = mask.mean(dim=(1, 2))
    assert mask.shape == (5, 8, 8) and torch.all(levels[1:] > levels[:-1])


def test_oom_on_single_frame_gives_guidance(monkeypatch):
    monkeypatch.setitem(bg_remove_utils.MODEL_CACHE, "BiRefNet", FakeModel(max_batch=0))
    with pytest.raises(RuntimeError, match="target_frame_count"):
        bg_remove_utils.predict_mask(torch.rand(2, 8, 8, 3), "BiRefNet")


def test_sample_workflow_widget_values_are_valid():
    workflow = json.loads((REPO / "workflows" / "whisker_nodes_all_nodes.json").read_text())
    for node in workflow["nodes"]:
        cls = NODE_CLASS_MAPPINGS.get(node["type"])
        if cls is None:
            continue
        values = list(node["widgets_values"])
        for name, spec in cls.INPUT_TYPES()["required"].items():
            if spec[0] == "IMAGE":
                continue
            value = values.pop(0)
            if name == "seed":
                values.pop(0)  # control_after_generate
            where = f"{node['type']}.{name} = {value!r}"
            if isinstance(spec[0], list):
                assert value in spec[0], where
            elif spec[0] == "BOOLEAN":
                assert isinstance(value, bool), where
            elif spec[0] in ("INT", "FLOAT"):
                assert not isinstance(value, bool), where
                assert spec[1]["min"] <= value <= spec[1]["max"], where
        assert not values, node["type"]


@pytest.mark.parametrize("total,target,expected", [
    (30, 16, [0, 1, 3, 5, 7, 9, 11, 13, 15, 16, 18, 20, 22, 24, 26, 28]),
    (12, 4, [0, 3, 6, 9]),
    (3, 16, [0, 1, 2]),
])
def test_frames_are_spread_over_the_whole_clip(total, target, expected):
    frames = torch.arange(total).view(total, 1, 1, 1)
    assert sprite_sheet._prune_frames(frames, target, 0, -1).flatten().tolist() == expected


def jumping_frames():
    """8x8 subject rising 4px per frame, growing to 8x12 in the last one."""
    alpha = torch.zeros(4, 32, 32)
    for i in range(4):
        alpha[i, 20 - 4 * i:28 - 4 * i, 10:18] = 1
    alpha[3, 16:20, 10:18] = 1
    return alpha


@pytest.mark.parametrize("bg_removal", ["none", "per-frame"])
@pytest.mark.parametrize("options,scale", [({}, 1), ({"fit_to_canvas": True}, 32 / 20)])
def test_sprite_sheet_keeps_motion_and_relative_size(monkeypatch, bg_removal, options, scale):
    alpha = jumping_frames()
    if bg_removal == "none":
        frames = torch.cat([torch.ones(4, 32, 32, 3), alpha.unsqueeze(-1)], dim=-1)
    else:
        frames = torch.ones(4, 32, 32, 3)
        monkeypatch.setattr(sprite_sheet, "predict_mask", lambda *_a, **_k: alpha)
    _, mask = sprite_sheet.SpriteSheetGenerator().generate(
        frames, 4, 0, -1, 4, 1, 0, bg_removal, "BiRefNet", 0, 0, 0, 0, **options
    )
    boxes = [bg_remove_utils.mask_bbox(cell, 0.5) for cell in mask[0].split(32, dim=1)]
    tops = [b[0] for b in boxes]
    heights = [b[2] - b[0] for b in boxes]
    for i in range(4):
        assert tops[0] - tops[i] == pytest.approx(4 * i * scale, abs=1)
    assert heights == pytest.approx([h * scale for h in (8, 8, 8, 12)], abs=1)


def test_sprite_sheet_with_blank_frames():
    alpha = jumping_frames()
    alpha[1] = 0
    for a in (alpha, torch.zeros_like(alpha)):
        frames = torch.cat([torch.ones(4, 32, 32, 3), a.unsqueeze(-1)], dim=-1)
        _, mask = sprite_sheet.SpriteSheetGenerator().generate(
            frames, 4, 0, -1, 4, 1, 0, "none", "BiRefNet", 0, 0, 0, 0
        )
        assert not mask[0, :, 32:64].any()
        assert mask.any() == a.any()
