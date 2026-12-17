import torch
from torch import nn

from hangul_verifier.model import ConditionalHangulVerifier, grayscale_conv


def test_grayscale_conversion_preserves_repeated_rgb_response():
    rgb=nn.Conv2d(3,16,3,2,1,bias=False)
    gray=grayscale_conv(rgb)
    image=torch.randn(3,1,64,64)
    assert torch.allclose(gray(image),rgb(image.repeat(1,3,1,1)),atol=2e-6)


def test_expected_character_changes_score_and_receives_gradient():
    torch.manual_seed(17)
    model=ConditionalHangulVerifier(pretrained=False)
    model.eval()
    image=torch.randn(2,1,64,64)
    image[1]=image[0]
    expected=torch.tensor([[0,0,0],[2,0,0]])
    output=model(image,expected)
    assert output.shape==(2,)
    assert output[0]!=output[1]
    output.sum().backward()
    assert all(emb.weight.grad is not None and emb.weight.grad.abs().sum()>0 for emb in model.embeddings)
