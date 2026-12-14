"""State-dict-only bundles with strict, versioned inference provenance."""
import copy
import hashlib
import math
import json
import pickle
from pathlib import Path

import torch

from .data import canonical,digest_value
from .hangul import normalize_expected
from .images import PREPROCESSING
from .model import ARCHITECTURE,ConditionalHangulVerifier

BASELINE_ARCHITECTURE={'backbone':'mobilenet_v3_small','version':1,'input_channels':1,
    'embedding_dim':128,'part_counts':[19,21,28],
    'part_labels':{'cho':list('ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'),
                   'jung':list('ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ'),
                   'jong':['']+list('ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ')}}
REPORT_CHECKS={'data_counts','character_coverage','positive_acceptance','near_false_acceptance',
               'normal_false_acceptance','counterfactual_30','blank_100','restore_1000',
               'baseline_comparison','test_integrity'}


class ArtifactError(ValueError):
    pass


def report_checks(report,characters):
    """Derive acceptance from counts/results, never from a claimed status."""
    try:
        summary=report['verifier']['summary'];by_char=report['verifier']['by_character']
        categories={'positive':'positive_accept_rate','near_negative':'near_false_accept_rate',
                    'normal_negative':'normal_false_accept_rate','blank_negative':'blank_false_accept_rate'}
        for item in [summary,*by_char.values()]:
            for category,field in categories.items():
                d=item['decisions'][category]
                if any(type(d[k]) is not int or d[k]<0 for k in ['count','accepted','rejected']):raise ArtifactError('Invalid decision counts')
                if d['accepted']+d['rejected']!=d['count'] or d['count']!=item['counts'].get(category,0):raise ArtifactError('Contradictory decision counts')
                rate=item[field]
                if (d['count']==0 and rate is not None) or (d['count']>0 and (type(rate) not in (int,float) or not math.isfinite(rate) or not math.isclose(rate,d['accepted']/d['count'],abs_tol=1e-12))):
                    raise ArtifactError('Rate does not match numerator/denominator')
        if set(by_char)!=set(characters):raise ArtifactError('Report character set differs')
        for category in categories:
            if sum(r['counts'].get(category,0) for r in by_char.values())!=summary['counts'].get(category,0):raise ArtifactError('Report class/global counts differ')
            for field in ['accepted','rejected']:
                if sum(r['decisions'][category][field] for r in by_char.values())!=summary['decisions'][category][field]:raise ArtifactError('Report class/global decisions differ')
        counter=report['counterfactual'];cases=counter['cases'];threshold=report['threshold']
        if type(threshold) not in (int,float) or not math.isfinite(threshold) or not 0<=threshold<=1:raise ArtifactError('Invalid report threshold')
        passed=0;axes={'cho':0,'jung':0,'jong':0}
        for case in cases:
            a,b=case['positive_score'],case['negative_score']
            if any(type(v) not in (float,int) or not math.isfinite(v) or not 0<=v<=1 for v in [a,b]):raise ArtifactError('Invalid fixed-case score')
            expected=bool(a>=threshold and b<threshold and a>b)
            if case['passed'] is not expected:raise ArtifactError('Fixed-case decision contradicts scores')
            passed+=expected;axes[case['axis']]+=1
        if counter['count']!=len(cases) or counter['passed']!=passed or counter['axes']!=axes:raise ArtifactError('Invalid fixed-case aggregates')
        restore=report['restore'];integrity=report['integrity'];counts=summary['counts']
        result={'data_counts':bool(report['acceptance_counts_ready'] and all(counts.get(c,0)>=1000 for c in list(categories)[:3])),
                'character_coverage':all(r['counts'].get(c,0)>0 for r in by_char.values() for c in list(categories)[:3]),
                'positive_acceptance':summary['positive_accept_rate'] is not None and summary['positive_accept_rate']>=.95,
                'near_false_acceptance':summary['near_false_accept_rate'] is not None and summary['near_false_accept_rate']<=.05,
                'normal_false_acceptance':summary['normal_false_accept_rate'] is not None and summary['normal_false_accept_rate']<=.01,
                'counterfactual_30':len({c['image_id'] for c in cases})>=30 and passed==len(cases) and all(axes.values()),
                'blank_100':summary['blank_images']>=100 and summary['blank_any_character_accept_rate']==0,
                'restore_1000':restore['count']>=1000 and restore['same_decisions']==restore['count'],
                'baseline_comparison':isinstance(report['baseline_version'],str) and report['baseline_version'].startswith('hr1-') and report['baseline']['summary']['counts']==counts,
                'test_integrity':integrity['source_digests_verified'] is True and integrity['frozen_model_digests_verified'] is True and integrity['split_overlap_count']==0}
        return {k:bool(v) for k,v in result.items()}
    except (KeyError,TypeError,ZeroDivisionError) as error:
        raise ArtifactError('Malformed evaluation evidence') from error


def state_digest(state):
    h=hashlib.sha256()
    for key,tensor in sorted(state.items()):
        if not isinstance(key,str) or not isinstance(tensor,torch.Tensor):raise ArtifactError('Invalid state_dict')
        tensor=tensor.detach().cpu().contiguous()
        h.update(canonical([key,str(tensor.dtype),list(tensor.shape)]).encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def decision_version(bundle):
    inference={k:bundle[k] for k in ['model_kind','architecture','component_order_version','supported_characters','preprocessing','decision']}
    prefix='hv1-' if bundle['model_kind']=='conditional_verifier' else 'hr1-'
    return prefix+digest_value([state_digest(bundle['model_state_dict']),inference])


def create_bundle(model,characters,threshold,provenance,kind='conditional_verifier',evaluation=None):
    architecture=copy.deepcopy(ARCHITECTURE if kind=='conditional_verifier' else BASELINE_ARCHITECTURE)
    decision={'state':'calibrated' if threshold is not None else 'trained_candidate',
              'threshold':None if threshold is None else float(threshold),'comparison':'>='}
    if kind=='legacy_recognizer':decision={'state':'recognizer_frozen','threshold':None,'comparison':'exact_parts'}
    result={'schema_version':1,'model_kind':kind,'model_state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
            'architecture':architecture,'component_order_version':'unicode-hangul-v1',
            'supported_characters':sorted(characters),'preprocessing':copy.deepcopy(PREPROCESSING),
            'decision':decision,'provenance':copy.deepcopy(provenance),
            'evaluation':evaluation or {'status':'not_evaluated','report_id':None}}
    # Force metadata to JSON primitives; in particular do not pickle TorchVersion/numpy scalars.
    state=result.pop('model_state_dict')
    import json
    result=json.loads(canonical(result));result['model_state_dict']=state
    result['model_version']=decision_version(result)
    validate_bundle(result,require_ready=False)
    return result


def validate_bundle(bundle,require_ready=True,require_verifier=False):
    required={'schema_version','model_kind','model_state_dict','architecture','component_order_version',
              'supported_characters','preprocessing','decision','provenance','evaluation','model_version'}
    if not isinstance(bundle,dict) or not required.issubset(bundle):raise ArtifactError('Incomplete bundle metadata')
    if type(bundle['schema_version']) is not int or bundle['schema_version']!=1 or bundle['component_order_version']!='unicode-hangul-v1':raise ArtifactError('Unsupported bundle version')
    kind=bundle['model_kind']
    if kind not in ('conditional_verifier','legacy_recognizer') or (require_verifier and kind!='conditional_verifier'):
        raise ArtifactError('Unsupported model kind')
    chars=bundle['supported_characters']
    if not isinstance(chars,list) or not chars or chars!=sorted(set(chars)) or any(normalize_expected(c)!=c for c in chars):
        raise ArtifactError('Invalid supported characters')
    if bundle['preprocessing']!=PREPROCESSING:raise ArtifactError('Unsupported preprocessing')
    if kind=='conditional_verifier' and bundle['architecture']!=ARCHITECTURE:raise ArtifactError('Unsupported architecture')
    if kind=='legacy_recognizer' and bundle['architecture']!=BASELINE_ARCHITECTURE:
        raise ArtifactError('Unsupported recognition architecture')
    decision=bundle['decision'];threshold=decision.get('threshold')
    if kind=='conditional_verifier':
        if threshold is not None and (type(threshold) not in (int,float) or not math.isfinite(threshold) or not 0<=threshold<=1):
            raise ArtifactError('Invalid threshold')
        if require_ready and (threshold is None or decision.get('state')!='calibrated' or decision.get('comparison')!='>='):
            raise ArtifactError('Model has not been calibrated')
    elif decision!={'state':'recognizer_frozen','threshold':None,'comparison':'exact_parts'}:
        raise ArtifactError('Invalid baseline decision')
    state=bundle['model_state_dict']
    if not isinstance(state,dict) or not state:raise ArtifactError('Missing weights')
    for value in state.values():
        if not isinstance(value,torch.Tensor) or (value.is_floating_point() and not torch.isfinite(value).all()):
            raise ArtifactError('Invalid/nonfinite weights')
    provenance=bundle['provenance']
    for key in ['dataset_id','dataset_definition_sha256','pair_sha256','dependency_lock_sha256','seed','training']:
        if key not in provenance:raise ArtifactError(f'Missing provenance: {key}')
    for key in ['dataset_definition_sha256','dependency_lock_sha256']:
        value=provenance[key]
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ArtifactError('Invalid provenance digest')
    if set(provenance['pair_sha256'])!={'train','validation','test'}:raise ArtifactError('Incomplete pair provenance')
    for value in provenance['pair_sha256'].values():
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):raise ArtifactError('Invalid pair digest')
    evaluation=bundle['evaluation'];status=evaluation.get('status');report=evaluation.get('report_id')
    if status not in ['not_evaluated','passed','failed'] or (status=='not_evaluated' and report is not None) or (status!='not_evaluated' and (not isinstance(report,str) or not report)):
        raise ArtifactError('Invalid evaluation metadata')
    if status!='not_evaluated':
        payload=evaluation.get('report')
        if not isinstance(payload,dict) or digest_value(payload)!=evaluation.get('report_sha256'):
            raise ArtifactError('Missing/inconsistent evaluation evidence')
        if payload.get('report_id')!=report or payload.get('status')!=status or payload.get('model_version')!=bundle['model_version']:
            raise ArtifactError('Evaluation does not identify this model')
        if payload.get('dataset_definition_sha256')!=provenance['dataset_definition_sha256']:raise ArtifactError('Evaluation dataset mismatch')
        checks=payload.get('checks')
        if not isinstance(checks,dict) or set(checks)!=REPORT_CHECKS or any(type(v) is not bool for v in checks.values()):
            raise ArtifactError('Evaluation report is incomplete')
        if (status=='passed')!=all(checks.values()):raise ArtifactError('Evaluation status contradicts checks')
        if checks!=report_checks(payload,chars):raise ArtifactError('Evaluation checks contradict measured results')
        if payload.get('threshold')!=threshold:raise ArtifactError('Evaluation threshold differs from decision')
        if payload.get('dataset_id')!=provenance['dataset_id'] or payload.get('test_pair_sha256')!=provenance['pair_sha256']['test']:
            raise ArtifactError('Evaluation provenance mismatch')
        if payload.get('report_id')!='rep1-'+digest_value({k:v for k,v in payload.items() if k!='report_id'}):
            raise ArtifactError('Invalid report identifier')
    if bundle['model_version']!=decision_version(bundle):raise ArtifactError('Decision version digest mismatch')
    return bundle


def save_bundle(path,bundle):
    validate_bundle(bundle,require_ready=False)
    path=Path(path)
    if path.exists():raise FileExistsError(f'Bundle exists: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    metadata={k:v for k,v in bundle.items() if k!='model_state_dict'}
    payload=json.loads(canonical(metadata));payload['model_state_dict']=bundle['model_state_dict']
    torch.save(payload,path)


def load_bundle(path,require_verifier=False,require_ready=True):
    try:
        bundle=torch.load(Path(path),map_location='cpu',weights_only=True)
        validate_bundle(bundle,require_ready,require_verifier)
        if bundle['model_kind']=='conditional_verifier':model=ConditionalHangulVerifier(pretrained=False)
        else:
            from mobilenet_contrastive_choseong_jung_jong import MobileNetMultiHead
            model=MobileNetMultiHead(19,21,28,128,weights=None)
        model.load_state_dict(bundle['model_state_dict'],strict=True);model.eval()
        return model,bundle
    except (ValueError,OSError,RuntimeError,KeyError,TypeError,pickle.UnpicklingError) as error:
        if isinstance(error,ArtifactError):raise
        raise ArtifactError(f'Invalid model bundle: {error}') from error
