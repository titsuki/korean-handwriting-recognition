"""Export the three-head recognition baseline as ChocoPada's single-file Core ML network."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval
from torchvision.models.mobilenetv3 import InvertedResidual
from torchvision.ops.misc import Conv2dNormActivation, SqueezeExcitation

from .artifacts import load_bundle

OUTPUTS = ("initial", "vowel", "finalSound")


def _specification(labels):
    try:
        from coremltools.proto import Model_pb2
    except ImportError as error:
        raise ValueError("Core ML export requires pip install -r requirements-coreml.txt") from error

    # Match the iPad resource, including its original metadata and implicit batch dimension.
    spec = Model_pb2.Model(specificationVersion=4)
    desc = spec.description
    desc.metadata.shortDescription = "Hangul Biyori / on-device recognition"
    desc.metadata.versionString = "1.0"
    ink = desc.input.add(name="ink").type.multiArrayType
    ink.shape.extend([1, 64, 64])
    ink.dataType = Model_pb2.ArrayFeatureType.FLOAT32
    for name, alphabet in zip(OUTPUTS, labels, strict=True):
        scores = desc.output.add(name=name).type.multiArrayType
        scores.shape.append(len(alphabet))
        scores.dataType = Model_pb2.ArrayFeatureType.FLOAT32
    return spec


class _MobileNetExporter:
    """Map the fixed MobileNetV3-Small blocks to Core ML neuralNetwork layers."""

    def __init__(self, spec):
        self.layers = spec.neuralNetwork.layers

    def layer(self, *inputs, name=None):
        name = name or f"v{len(self.layers)}"
        return self.layers.add(name=name, input=inputs, output=[name])

    def convolution(self, x, block):
        conv = fuse_conv_bn_eval(block[0], block[1])
        layer = self.layer(x)
        params = layer.convolution
        params.outputChannels = conv.out_channels
        params.kernelChannels = conv.in_channels // conv.groups
        params.nGroups = conv.groups
        params.kernelSize.extend(conv.kernel_size)
        params.stride.extend(conv.stride)
        params.dilationFactor.extend(conv.dilation)
        # PyTorch pads both sides equally, including for stride-2 depthwise filters.
        for pad in conv.padding:
            params.valid.paddingAmounts.borderAmounts.add(startEdgeSize=pad, endEdgeSize=pad)
        params.hasBias = True
        params.weights.floatValue.extend(conv.weight.flatten().tolist())
        params.bias.floatValue.extend(conv.bias.tolist())
        return self.activation(layer.name, block[2]) if len(block) > 2 else layer.name

    def activation(self, x, module):
        layer = self.layer(x)
        if isinstance(module, nn.ReLU):
            layer.activation.ReLU.SetInParent()
        elif isinstance(module, (nn.Hardsigmoid, nn.Hardswish)):
            layer.activation.sigmoidHard.alpha = 1 / 6
            layer.activation.sigmoidHard.beta = 0.5
            if isinstance(module, nn.Hardswish):
                return self.multiply(x, layer.name)
        else:
            raise ValueError(f"Unsupported activation: {module}")
        return layer.name

    def multiply(self, x, scale):
        layer = self.layer(x, scale)
        layer.multiply.SetInParent()
        return layer.name

    def average(self, x):
        layer = self.layer(x)
        layer.pooling.type = layer.pooling.AVERAGE
        layer.pooling.valid.SetInParent()
        layer.pooling.globalPooling = True
        return layer.name

    def linear(self, x, module, name=None):
        # After global pooling the squeeze-and-excitation 1x1 filters are linear maps.
        layer = self.layer(x, name=name)
        params = layer.innerProduct
        params.outputChannels, params.inputChannels = module.weight.shape[:2]
        params.hasBias = True
        params.weights.floatValue.extend(module.weight.flatten().tolist())
        bias = module.bias.tolist() if module.bias is not None else [0.0] * params.outputChannels
        params.bias.floatValue.extend(bias)
        return layer.name

    def feature(self, x, block):
        if isinstance(block, Conv2dNormActivation):
            return self.convolution(x, block)
        if isinstance(block, SqueezeExcitation):
            scale = self.linear(self.average(x), block.fc1)
            scale = self.activation(scale, block.activation)
            scale = self.linear(scale, block.fc2)
            return self.multiply(x, self.activation(scale, block.scale_activation))
        if isinstance(block, InvertedResidual):
            residual = x
            for child in block.block:
                x = self.feature(x, child)
            if block.use_res_connect:
                layer = self.layer(x, residual)
                layer.add.SetInParent()
                x = layer.name
            return x
        raise ValueError(f"Unsupported MobileNet block: {block}")

    def build(self, model):
        x = "ink"
        for block in model.features:
            x = self.feature(x, block)
        x = self.linear(self.average(x), model.embedding)
        # All three heads share the same Hardswish and dropout is disabled in eval mode.
        x = self.activation(x, model.cho_head[0])
        for name, head in zip(OUTPUTS, (model.cho_head, model.jung_head, model.jong_head), strict=True):
            self.linear(x, head[-1], name)


@torch.no_grad()
def export_coreml(baseline, out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Output exists: {out}")
    model, bundle = load_bundle(baseline)
    if bundle["model_kind"] != "legacy_recognizer":
        raise ValueError("Expected baseline.pt from train --mode baseline")
    parts = bundle["architecture"]["part_labels"]
    labels = [parts[key] for key in ("cho", "jung", "jong")]
    metadata = {
        "labels": labels,
        "supported": "".join(bundle["supported_characters"]),
        "version": bundle["model_version"],
    }
    spec = _specification(labels)
    _MobileNetExporter(spec).build(model)
    payload = spec.SerializeToString()
    out.mkdir(parents=True)
    (out / "HangulMobile.mlmodel").write_bytes(payload)
    (out / "HangulMobile.bin").write_bytes(payload)
    (out / "Labels.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    return {"out": str(out), "model_version": metadata["version"], "supported_characters": len(metadata["supported"])}
