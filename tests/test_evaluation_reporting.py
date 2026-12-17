from types import SimpleNamespace

import numpy as np
import pytest

from hangul_verifier.artifacts import create_bundle,load_bundle,save_bundle
from hangul_verifier.data import DataError,QualityError,load_definition,prepare_dataset
from hangul_verifier.model import ConditionalHangulVerifier
from hangul_verifier.reporting import create_freeze,evaluate
from mobilenet_contrastive_choseong_jung_jong import MobileNetMultiHead
from test_data_integrity import write_hgu
from test_artifact_roundtrip import provenance


def test_failed_acceptance_is_reported_and_cannot_be_retested_with_changed_decision(tmp_path):
    rng=np.random.default_rng(29)
    chars=['가','각','거','걱','나','낙','너','넉']
    for split,n in [('train',48),('test',24)]:
        for char in chars:
            write_hgu(tmp_path/split/f'{ord(char)}.hgu1',[(char,rng.integers(0,256,(16,16),dtype=np.uint8)) for _ in range(n)])
    data=tmp_path/'dataset';metadata=prepare_dataset([tmp_path/'train'],[tmp_path/'test'],data,validation_fraction=.25,min_pairs=1)
    p=provenance();p['dataset_id']=metadata['dataset_id'];p['dataset_definition_sha256']=metadata['definition_sha256']
    p['pair_sha256']={s:metadata['manifests'][f'{s}_pairs.jsonl'] for s in ['train','validation','test']}
    v=tmp_path/'verifier.pt';b=tmp_path/'baseline.pt'
    model=ConditionalHangulVerifier(pretrained=False)
    save_bundle(v,create_bundle(model,chars,.5,p))
    save_bundle(b,create_bundle(MobileNetMultiHead(19,21,28,128,weights=None),chars,None,p,kind='legacy_recognizer'))
    freeze=tmp_path/'freeze.json';create_freeze(data,v,b,freeze)
    args=SimpleNamespace(data=data,verifier=v,baseline=b,freeze=freeze,out=tmp_path/'result')
    with pytest.raises(QualityError):evaluate(args)
    _,result=load_bundle(args.out/'verifier.pt',require_verifier=True)
    assert result['evaluation']['status']=='failed'
    assert not result['evaluation']['report']['checks']['data_counts']
    assert (args.out/'report.json').exists()
    changed=tmp_path/'changed.pt';save_bundle(changed,create_bundle(model,chars,.75,p))
    freeze2=tmp_path/'freeze2.json';create_freeze(data,changed,b,freeze2)
    args.verifier=changed;args.freeze=freeze2;args.out=tmp_path/'forbidden'
    with pytest.raises(DataError,match='already used'):evaluate(args)
    assert not args.out.exists()


def test_fixed_cases_can_include_spec_examples_absent_from_random_pairs(tmp_path):
    from hangul_verifier.reporting import acceptance_pairs
    chars=['가','각','나','낙']
    images=[{'image_id':str(i),'label':c,'kind':'handwritten','eligible':True,'split':'test'} for i,c in enumerate(chars)]
    result=acceptance_pairs([{'image_id':'0','expected_char':'나'}],images,chars)
    assert result[0]['near_axis']=='cho' and result[0]['expected_parts']==[2,0,0]
    with pytest.raises(DataError,match='component'):
        acceptance_pairs([{'image_id':'0','expected_char':'낙'}],images,chars)
