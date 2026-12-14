"""One shared MobileNet conditioned on the expected syllable's components."""
import torch
from torch import nn
from torchvision import models

ARCHITECTURE={'backbone':'mobilenet_v3_small','version':1,'width_mult':1.0,'reduced_tail':False,
              'input_channels':1,'image_dim':128,'component_dim':16,'fusion_dim':128,'dropout':.2}


def grayscale_conv(rgb):
    result=nn.Conv2d(1,rgb.out_channels,rgb.kernel_size,rgb.stride,rgb.padding,bias=False)
    with torch.no_grad():result.weight.copy_(rgb.weight.sum(1,keepdim=True))
    return result


class ConditionalHangulVerifier(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__()
        weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        base=models.mobilenet_v3_small(weights=weights,width_mult=1.0,reduced_tail=False)
        base.features[0][0]=grayscale_conv(base.features[0][0])
        self.features,self.avgpool=base.features,base.avgpool
        self.image_projection=nn.Sequential(nn.Linear(base.classifier[0].in_features,128),nn.Hardswish())
        self.embeddings=nn.ModuleList([nn.Embedding(n,16) for n in [19,21,28]])
        self.fusion=nn.Sequential(nn.Linear(176,128),nn.Hardswish(),nn.Dropout(.2),nn.Linear(128,1))

    def encode(self,x):
        return self.image_projection(self.avgpool(self.features(x)).flatten(1))

    def score(self,images,parts):
        text=torch.cat([embedding(parts[:,i]) for i,embedding in enumerate(self.embeddings)],dim=1)
        return self.fusion(torch.cat([images,text],dim=1)).squeeze(1)

    def forward(self,x,parts):
        return self.score(self.encode(x),parts)


def set_backbone_frozen(model,frozen):
    for parameter in model.features.parameters():parameter.requires_grad_(not frozen)
    model.features.train(model.training and not frozen)
