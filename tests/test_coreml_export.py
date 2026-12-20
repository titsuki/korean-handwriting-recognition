"""ChocoPada's resource contract and numerical checks without an Apple runtime."""
import json
import sys

import pytest
import torch
from torch.nn import functional as F

from hangul_verifier.__main__ import main
from hangul_verifier.artifacts import create_bundle, save_bundle
from hangul_verifier.coreml import export_coreml
from mobilenet_contrastive_choseong_jung_jong import CHO, JUNG, JONG, MobileNetMultiHead
from test_artifact_roundtrip import bundle, provenance


def run_layers(spec, ink):
    """Evaluate the serialized parameters independently of the exporter on Linux."""
    values = {"ink": ink}
    for layer in spec.neuralNetwork.layers:
        kind = layer.WhichOneof("layer")
        p = getattr(layer, kind)
        x = values[layer.input[0]]
        if kind == "convolution":
            weights = torch.tensor(p.weights.floatValue).reshape(
                p.outputChannels, p.kernelChannels, *p.kernelSize
            )
            padding = [edge.startEdgeSize for edge in p.valid.paddingAmounts.borderAmounts]
            y = F.conv2d(x, weights, torch.tensor(p.bias.floatValue), tuple(p.stride),
                         padding, tuple(p.dilationFactor), p.nGroups)
        elif kind == "innerProduct":
            weights = torch.tensor(p.weights.floatValue).reshape(p.outputChannels, p.inputChannels)
            y = F.linear(x.flatten(1), weights, torch.tensor(p.bias.floatValue))[:, :, None, None]
        elif kind == "activation" and p.HasField("ReLU"):
            y = x.relu()
        elif kind == "activation" and p.HasField("sigmoidHard"):
            y = (x * p.sigmoidHard.alpha + p.sigmoidHard.beta).clamp(0, 1)
        elif kind == "pooling":
            assert p.globalPooling and p.type == p.AVERAGE
            y = x.mean((2, 3), keepdim=True)
        elif kind == "multiply":
            y = x * values[layer.input[1]]
        elif kind == "add":
            y = x + values[layer.input[1]]
        else:
            pytest.fail(f"Unexpected Core ML layer: {layer}")
        values[layer.output[0]] = y
    return [values[out.name].flatten(1) for out in spec.description.output]


@pytest.fixture
def baseline(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = MobileNetMultiHead(19, 21, 28, weights=None).eval()
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.normal_(0, 0.3)
                module.running_var.uniform_(0.5, 1.5)
    item = create_bundle(model, ["한", "가"], None, provenance(), kind="legacy_recognizer")
    path = tmp_path / "baseline.pt"
    save_bundle(path, item)
    return path, model, item["model_version"]


def test_export_resources_and_scores(tmp_path, baseline, capsys):
    proto = pytest.importorskip("coremltools.proto.Model_pb2")
    path, model, version = baseline
    out = tmp_path / "export"
    assert main(["export-coreml", "--baseline", str(path), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["model_version"] == version
    assert json.loads((out / "Labels.json").read_text(encoding="utf-8")) == {
        "labels": [list(CHO), list(JUNG), JONG], "supported": "가한", "version": version,
    }
    raw = (out / "HangulMobile.bin").read_bytes()
    assert (out / "HangulMobile.mlmodel").read_bytes() == raw
    spec = proto.Model.FromString(raw)
    assert spec.specificationVersion == 4 and spec.WhichOneof("Type") == "neuralNetwork"
    desc = spec.description
    assert [(f.name, list(f.type.multiArrayType.shape)) for f in desc.input] == [("ink", [1, 64, 64])]
    assert [(f.name, list(f.type.multiArrayType.shape)) for f in desc.output] == [
        ("initial", [19]), ("vowel", [21]), ("finalSound", [28]),
    ]
    assert all(f.type.multiArrayType.dataType == proto.ArrayFeatureType.FLOAT32
               for f in [*desc.input, *desc.output])
    ink = torch.linspace(-1, 1, 2 * 64 * 64).reshape(2, 1, 64, 64)
    with torch.inference_mode():
        for actual, expected in zip(run_layers(spec, ink), model(ink), strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_reject_verifier_and_existing_directories(tmp_path):
    path = tmp_path / "verifier.pt"
    save_bundle(path, bundle())
    with pytest.raises(ValueError, match="--mode baseline"):
        export_coreml(path, tmp_path / "export")
    assert not (tmp_path / "export").exists()
    with pytest.raises(FileExistsError):
        export_coreml(path, tmp_path)


def test_missing_optional_dependency(tmp_path, baseline, monkeypatch):
    monkeypatch.setitem(sys.modules, "coremltools.proto", None)
    with pytest.raises(ValueError, match="requirements-coreml.txt"):
        export_coreml(baseline[0], tmp_path / "export")
    assert not (tmp_path / "export").exists()
