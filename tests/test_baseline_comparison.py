import pytest
import torch

from hangul_verifier.training import baseline_training_indices
from hangul_verifier.artifacts import create_bundle,load_bundle,save_bundle
from mobilenet_contrastive_choseong_jung_jong import BatchHardTripletLoss,MobileNetMultiHead
from test_artifact_roundtrip import provenance


def test_singletons_do_not_dilute_triplet_loss():
    embedding=torch.tensor([[0.,0.],[1.,0.],[.5,0.]],requires_grad=True)
    labels=torch.tensor([0,0,1])
    loss=BatchHardTripletLoss(.2)(embedding,labels)
    assert loss.item()==pytest.approx(.7)
    loss.backward();assert embedding.grad is not None
    singleton=torch.zeros(1,2,requires_grad=True)
    zero=BatchHardTripletLoss(.2)(singleton,torch.tensor([0]))
    assert zero.item()==0;zero.backward()


def test_baseline_uses_unique_images_not_pair_frequency():
    split={'images':[{'cache_index':0,'label':None},{'cache_index':1,'label':'가'},
                      {'cache_index':2,'label':'나'},{'cache_index':1,'label':'가'}],
           'pairs':[{'image_id':'duplicated-negative'}]*100}
    assert baseline_training_indices(split).tolist()==[1,2]


def test_baseline_offline_roundtrip_and_api_rejects_legacy_kind(tmp_path):
    model=MobileNetMultiHead(19,21,28,128,weights=None).eval()
    item=create_bundle(model,['가','나'],None,provenance(),kind='legacy_recognizer')
    path=tmp_path/'baseline.pt';save_bundle(path,item)
    restored,_=load_bundle(path)
    x=torch.randn(2,1,64,64)
    with torch.inference_mode():
        for a,b in zip(model(x),restored(x)):assert torch.equal(a,b)
    with pytest.raises(ValueError):load_bundle(path,require_verifier=True)
