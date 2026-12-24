"""Model loading, using a tiny model with BiRefNet/RMBG-2.0's quirks."""
import json
import sys
import types

import pytest
import torch
from safetensors.torch import save_file

from whisker_nodes.utils import bg_remove_utils

# Like the real remote code: no post_init(), self.config replaced by a plain
# object, and .item() calls while constructing.
REMOTE_CODE = """
import torch
from transformers import PretrainedConfig, PreTrainedModel

class TinyConfig(PretrainedConfig):
    model_type = "tinyseg"

class Config:
    pass

class TinySeg(PreTrainedModel):
    config_class = TinyConfig

    def __init__(self, bb_pretrained=True, config=TinyConfig()):
        super().__init__(config)
        self.config = Config()
        self.rates = [x.item() for x in torch.linspace(0, 0.1, 3)]
        self.conv = torch.nn.Conv2d(3, 1, 1)

    def forward(self, x):
        return [self.conv(x)]
"""


def write_model(path, weights):
    path.mkdir(parents=True)
    (path / "tinyseg.py").write_text(REMOTE_CODE)
    (path / "config.json").write_text(json.dumps({
        "model_type": "tinyseg",
        "auto_map": {
            "AutoConfig": "tinyseg.TinyConfig",
            "AutoModelForImageSegmentation": "tinyseg.TinySeg",
        },
    }))
    save_file(weights, str(path / "model.safetensors"), metadata={"format": "pt"})


@pytest.fixture
def use_model(monkeypatch, tmp_path):
    monkeypatch.setattr(bg_remove_utils, "MODEL_CACHE", {})

    def use(weights):
        write_model(tmp_path / "model", weights)
        monkeypatch.setattr(bg_remove_utils, "_local_model_path", lambda _name: str(tmp_path / "model"))

    return use


def test_loads_birefnet_style_model_with_its_weights(use_model):
    use_model({"conv.weight": torch.zeros(1, 3, 1, 1), "conv.bias": torch.full((1,), 2.0)})
    mask = bg_remove_utils.predict_mask(torch.rand(3, 16, 24, 3), "BiRefNet", batch_size=2)
    assert mask.shape == (3, 16, 24)
    assert torch.allclose(mask, torch.tensor(2.0).sigmoid())


@pytest.mark.parametrize("layout", ["bin", "sharded"])
def test_loads_other_local_weight_formats(use_model, tmp_path, layout):
    weights = {"conv.weight": torch.zeros(1, 3, 1, 1), "conv.bias": torch.full((1,), 2.0)}
    use_model(weights)
    model_dir = tmp_path / "model"
    (model_dir / "model.safetensors").unlink()
    if layout == "bin":
        torch.save(weights, model_dir / "pytorch_model.bin")
    else:
        names = {k: f"model-0000{i}-of-00002.safetensors" for i, k in enumerate(weights, 1)}
        for key, name in names.items():
            save_file({key: weights[key]}, str(model_dir / name), metadata={"format": "pt"})
        (model_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 16}, "weight_map": names})
        )
    mask = bg_remove_utils.predict_mask(torch.rand(1, 8, 8, 3), "BiRefNet")
    assert torch.allclose(mask, torch.tensor(2.0).sigmoid())


def test_incomplete_weights_are_an_error(use_model):
    import transformers

    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("from_pretrained only warns")
    use_model({"conv.weight": torch.zeros(1, 3, 1, 1)})
    with pytest.raises(RuntimeError, match="conv.bias"):
        bg_remove_utils.load_model("BiRefNet")


@pytest.mark.parametrize("key,folder", [("rmbg", "my-bg-models"), ("checkpoints", "rmbg")])
def test_finds_weights_in_extra_model_paths(monkeypatch, tmp_path, key, folder):
    write_model(tmp_path / folder / "RMBG-2.0", {"x": torch.zeros(1)})
    registered = tmp_path / (folder if key == "rmbg" else key)
    monkeypatch.setitem(sys.modules, "folder_paths", types.SimpleNamespace(
        models_dir=str(tmp_path / "none"),
        folder_names_and_paths={key: ([str(registered)], set())},
    ))
    assert bg_remove_utils._local_model_path("RMBG-2.0") == str(tmp_path / folder / "RMBG-2.0")
