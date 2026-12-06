"""CPU-only tests on synthetic data: no APTOS/EyePACS, no pretrained downloads, no checkpoints."""
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

import data
import model as dr_model
import predict
import train
from gradcam import GradCAM


def make_tree(root, files):
    """files: list of (split, grade, filename)."""
    for split, grade, name in files:
        d = root / split / str(grade)
        d.mkdir(parents=True, exist_ok=True)
        arr = np.random.RandomState(0).randint(0, 255, (40, 40, 3), dtype=np.uint8)
        Image.fromarray(arr).save(d / name)


def test_base_id_takes_token_before_first_dash():
    assert data.base_id("x/y/abc123-600-FA.jpg") == "abc123"
    assert data.base_id("plain.jpg") == "plain"


def test_transforms_shapes_and_preprocess():
    rgb = np.random.RandomState(1).randint(0, 255, (50, 70, 3), dtype=np.uint8)
    for train_mode in (True, False):
        out = data.build_transforms(64, train=train_mode)(image=rgb)["image"]
        assert out.shape == (3, 64, 64) and out.dtype == torch.float32
    assert data.preprocess(rgb, 64).shape == (1, 3, 64, 64)


def test_albfolder_originals_only_and_deleak(tmp_path):
    make_tree(tmp_path, [("val", 0, "aaa-600.jpg"), ("val", 0, "aaa-600-FA.jpg"),
                         ("val", 1, "bbb-600.jpg"), ("val", 1, "ccc-600.jpg")])
    ds = data.AlbFolder(tmp_path / "val", transform=data.build_transforms(32, train=False),
                        originals_only=True)
    assert sorted(data.base_id(p) for p, _ in ds.samples) == ["aaa", "bbb", "ccc"]  # augmented copy dropped
    ds = data.AlbFolder(tmp_path / "val", transform=data.build_transforms(32, train=False),
                        originals_only=True, exclude_base_ids={"aaa", "bbb"})
    assert [data.base_id(p) for p, _ in ds.samples] == ["ccc"]
    x, y = ds[0]
    assert x.shape == (3, 32, 32) and y == 1


def test_albfolder_asserts_when_filters_remove_everything(tmp_path):
    make_tree(tmp_path, [("val", 0, "aaa-600.jpg")])
    with pytest.raises(AssertionError):
        data.AlbFolder(tmp_path / "val", originals_only=True, exclude_base_ids={"aaa"})


def test_class_weights_upweight_rare_class(tmp_path):
    make_tree(tmp_path, [("train", 0, f"a{i}-600.jpg") for i in range(6)]
              + [("train", 1, "b0-600.jpg"), ("train", 1, "b1-600.jpg")])
    ds = data.AlbFolder(tmp_path / "train", transform=data.build_transforms(32, train=False))
    w = data.class_weights(ds)
    assert w[1] > w[0] and w.shape == (2,)


def test_make_loaders_deleaks_val_against_train(tmp_path):
    make_tree(tmp_path, [("train", 0, "aaa-600.jpg"), ("train", 1, "bbb-600.jpg"),
                         ("val", 0, "aaa-600.jpg"), ("val", 1, "zzz-600.jpg")])
    _, val_ds, _, _ = data.make_loaders(tmp_path, img_size=32, batch_size=1, workers=0)
    assert [data.base_id(p) for p, _ in val_ds.samples] == ["zzz"]


def test_build_model_freezes_early_stages_and_has_five_outputs():
    m = dr_model.build_model(num_classes=5, pretrained=False, freeze=True)
    assert m.classifier.out_features == 5
    frozen = [n for n, p in m.named_parameters() if not p.requires_grad]
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert frozen and all(n.startswith(("conv_stem", "bn1", "blocks.0", "blocks.1", "blocks.2",
                                        "blocks.3", "blocks.4")) for n in frozen)
    assert any(n.startswith("classifier") for n in trainable)
    assert all(p.requires_grad for p in dr_model.build_model(pretrained=False, freeze=False).parameters())


def test_target_layers_and_gradcam_on_real_architecture():
    m = dr_model.build_model(pretrained=False, freeze=False).eval()
    assert dr_model.target_layer(m) is m.blocks[4]
    assert dr_model.target_layer_coarse(m) is m.conv_head
    cam, cls = GradCAM(m, dr_model.target_layer(m))(torch.randn(1, 3, 96, 96), class_idx=2)
    assert cls == 2 and cam.ndim == 2 and 0.0 <= cam.min() and cam.max() <= 1.0 + 1e-6


def test_predict_load_model_errors_and_roundtrip(tmp_path):
    with pytest.raises(predict.PredictError, match="not found"):
        predict.load_model(tmp_path / "nope.pt", "cpu")
    bad = tmp_path / "bad.pt"
    torch.save({"model": {"x": torch.zeros(1)}}, bad)
    with pytest.raises(predict.PredictError, match="doesn't match"):
        predict.load_model(bad, "cpu")
    good = tmp_path / "good.pt"
    net = dr_model.build_model(pretrained=False, freeze=False)
    torch.save({"model": net.state_dict(), "img_size": 64}, good)
    loaded, size = predict.load_model(good, "cpu")
    assert size == 64 and not loaded.training


def test_train_evaluate_metrics_and_confusion_matrix():
    class Fixed(nn.Module):
        """Predicts class 0 for every input."""
        def forward(self, x):
            out = torch.zeros(x.shape[0], 5)
            out[:, 0] = 1.0
            return out

    x = torch.zeros(6, 3, 4, 4)
    y = torch.tensor([0, 0, 0, 1, 2, 4])
    qwk, acc, cm, report = train.evaluate(Fixed(), DataLoader(TensorDataset(x, y), batch_size=3),
                                          "cpu")
    assert acc == pytest.approx(3 / 6)
    assert cm.shape == (5, 5) and cm[:, 0].sum() == 6 and cm[0, 0] == 3
    assert isinstance(report, str) and "support" in report
