import copy

import pytest
import torch
from torchvision import models

from hangul_verifier.artifacts import ArtifactError,create_bundle,load_bundle,save_bundle
from hangul_verifier.model import ConditionalHangulVerifier


def provenance():
    return {'dataset_id':'fixture','dataset_definition_sha256':'1'*64,
            'pair_sha256':{s:'2'*64 for s in ['train','validation','test']},
            'dependency_lock_sha256':'3'*64,'seed':42,'training':{'initialization':'random'}}


def bundle():
    return create_bundle(ConditionalHangulVerifier(pretrained=False),['가','나'],.5,provenance())


def test_offline_strict_roundtrip(tmp_path,monkeypatch):
    model=ConditionalHangulVerifier(pretrained=False).eval()
    item=create_bundle(model,['가','나'],.5,provenance())
    path=tmp_path/'model.pt';save_bundle(path,item)
    original=models.mobilenet_v3_small
    def offline(*args,**kwargs):
        assert kwargs.get('weights') is None
        return original(*args,**kwargs)
    monkeypatch.setattr(models,'mobilenet_v3_small',offline)
    restored,metadata=load_bundle(path,require_verifier=True)
    x=torch.randn(3,1,64,64);parts=torch.tensor([[0,0,0],[2,0,0],[0,0,0]])
    with torch.inference_mode():assert torch.equal(model(x,parts),restored(x,parts))
    assert metadata['model_version']==item['model_version']
    with pytest.raises(FileExistsError):save_bundle(path,item)


@pytest.mark.parametrize('field',['architecture','provenance','preprocessing','decision','component_order_version'])
def test_incomplete_bundle_is_rejected(tmp_path,field):
    item=bundle();del item[field]
    path=tmp_path/'bad.pt';torch.save(item,path)
    with pytest.raises(ArtifactError):load_bundle(path)


def test_diagnostic_and_nonfinite_weights_are_rejected(tmp_path):
    item=create_bundle(ConditionalHangulVerifier(pretrained=False),['가','나'],None,provenance())
    path=tmp_path/'diagnostic.pt';save_bundle(path,item)
    with pytest.raises(ArtifactError):load_bundle(path)
    item=bundle();next(v for v in item['model_state_dict'].values() if v.is_floating_point()).flatten()[0]=float('nan')
    path=tmp_path/'nan.pt';torch.save(item,path)
    with pytest.raises(ArtifactError):load_bundle(path)


@pytest.mark.parametrize('version',[999,True,'1'])
def test_schema_version_type_and_value_are_strict(tmp_path,version):
    item=bundle();item['schema_version']=version
    path=tmp_path/'unknown.pt';torch.save(item,path)
    with pytest.raises(ArtifactError):load_bundle(path)


def test_shape_mismatch_is_rejected_even_with_fresh_digest(tmp_path):
    from hangul_verifier.artifacts import decision_version
    item=bundle();key=next(k for k in item['model_state_dict'] if k.endswith('weight'))
    item['model_state_dict'][key]=torch.zeros(1)
    item['model_version']=decision_version(item)
    path=tmp_path/'shape.pt';torch.save(item,path)
    with pytest.raises(ArtifactError):load_bundle(path)


def test_passed_status_requires_full_evaluation_evidence(tmp_path):
    from hangul_verifier.data import digest_value
    item=bundle()
    report={'report_id':'pretend','status':'passed','model_version':item['model_version'],
            'dataset_definition_sha256':item['provenance']['dataset_definition_sha256']}
    item['evaluation']={'status':'passed','report_id':'pretend','report':report,'report_sha256':digest_value(report)}
    path=tmp_path/'no-evidence.pt';torch.save(item,path)
    with pytest.raises(ArtifactError):load_bundle(path)
