import numpy as np
import pytest

from hangul_verifier.data import DataError,QualityError
from hangul_verifier.evaluation import rank_auc,select_threshold


def categories():
    return [{'category':c,'image_id':str(i)} for i,c in enumerate(['positive','positive','near_negative','normal_negative','blank_negative'])]


def test_feasible_threshold_and_exact_boundary():
    scores=np.array([.8,.9,.05,.01,.001],np.float32)
    threshold,summary=select_threshold(scores,categories())
    assert threshold==float(scores[0])
    assert summary['positive_accept_rate']==1 and summary['near_false_accept_rate']==0
    assert summary['feasible']


def test_infeasible_does_not_fabricate_calibrated_threshold():
    threshold,summary=select_threshold(np.full(5,.5,np.float32),categories())
    assert threshold is None and not summary['feasible']
    assert summary['near_false_accept_rate']==1


def test_nonfinite_and_missing_categories_rejected():
    with pytest.raises(DataError):select_threshold(np.array([np.nan]*5),categories())
    with pytest.raises(QualityError):select_threshold(np.array([.5,.7]),categories()[:2])
    assert rank_auc([.5,.5],[.5,.5])==.5
    assert rank_auc([1,1],[0,0])==1


def test_backbone_freeze_includes_bn_and_can_be_reversed():
    import torch
    from hangul_verifier.model import ConditionalHangulVerifier,set_backbone_frozen
    model=ConditionalHangulVerifier(pretrained=False).train()
    set_backbone_frozen(model,True)
    assert not model.features.training
    assert not any(p.requires_grad for p in model.features.parameters())
    bn=next(m for m in model.features.modules() if isinstance(m,torch.nn.BatchNorm2d))
    before=bn.running_mean.clone()
    model(torch.randn(3,1,64,64),torch.zeros(3,3,dtype=torch.long)).sum().backward()
    assert torch.equal(before,bn.running_mean)
    set_backbone_frozen(model,False)
    assert model.features.training and all(p.requires_grad for p in model.features.parameters())


def test_training_never_loads_test_and_unmet_only_saves_diagnostic(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from test_data_integrity import make_sources
    from hangul_verifier.data import prepare_dataset
    from hangul_verifier import training
    train,test=make_sources(tmp_path/'raw')
    data=tmp_path/'dataset'
    prepare_dataset([train],[test],data,validation_fraction=.25,min_pairs=1)
    actual=training.load_split;seen=[]
    def guarded(path,split,*args,**kwargs):
        assert split!='test','Training attempted to consume final images'
        seen.append(split);return actual(path,split,*args,**kwargs)
    monkeypatch.setattr(training,'load_split',guarded)
    args=SimpleNamespace(data=data,out=tmp_path/'train',mode='verifier',epochs=1,batch=32,lr=.001,
                         seed=11,device='cpu',initialization='random')
    with pytest.raises(QualityError):training.train(args)
    assert set(seen)=={'train','validation'}
    assert (args.out/'diagnostic.pt').exists() and not (args.out/'calibrated.pt').exists()


def test_character_averages_exclude_unmeasured_values():
    from hangul_verifier.evaluation import detailed_metrics
    pairs=[{'category':'positive','image_id':'a','expected_char':'가','near_axis':None},
           {'category':'near_negative','image_id':'b','expected_char':'가','near_axis':'cho'},
           {'category':'positive','image_id':'c','expected_char':'나','near_axis':None}]
    result=detailed_metrics(np.array([.9,.1,.2],np.float32),pairs,.5,['가','나','각'])
    assert result['summary']['positive_accept_rate']==.5
    assert result['by_character']['각']['positive_accept_rate'] is None
    assert result['macro']['positive_accept_rate']==.5
    assert result['macro']['near_false_accept_rate']==0
    assert result['near_axes']['jung']['false_accept_rate'] is None
