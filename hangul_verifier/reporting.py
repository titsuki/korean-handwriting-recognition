"""Immutable final evaluations and concrete runtime benchmarks."""
from contextlib import contextmanager
import copy
import fcntl
import inspect
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from PIL import Image
import torch
import torchvision

from .artifacts import REPORT_CHECKS,load_bundle,report_checks,save_bundle
from .data import DataError,QualityError,digest_value,file_digest,load_definition,load_split,read_jsonl,write_json
from .evaluation import detailed_metrics,score_dataset
from .images import preprocess_image,resize_image
from .model import ConditionalHangulVerifier
from .hangul import decompose


def inference_code_digest():
    return digest_value([inspect.getsource(obj) for obj in [ConditionalHangulVerifier,resize_image,preprocess_image,score_dataset]])


def cpu_runtime():
    model='unknown'
    info=Path('/proc/cpuinfo')
    if info.exists():
        model=next((line.split(':',1)[1].strip() for line in info.read_text().splitlines() if line.startswith('model name')),'unknown')
    return {'python':platform.python_version(),'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),
            'platform':platform.platform(),'machine':platform.machine(),'cpu_model':model,
            'intra_threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads()}


def acceptance_pairs(cases,images,characters):
    lookup={r['image_id']:r for r in images};result=[]
    for case in cases:
        image_id=case['image_id'];expected=case['expected_char'];r=lookup.get(image_id)
        if r is None or r['kind']!='handwritten' or r['split']!='test' or not r['eligible'] or expected not in characters:
            raise DataError('Invalid fixed image/character')
        actual=decompose(r['label']);parts=decompose(expected)
        axes=[i for i,(a,b) in enumerate(zip(actual,parts)) if a!=b]
        if len(axes)!=1:raise DataError('Fixed counterfactual requires exactly one component difference')
        result.append({'pair_id':digest_value([image_id,expected,'pairs-v1']),'image_id':image_id,'expected_char':expected,
                       'expected_parts':list(parts),'target':0,'category':'near_negative','near_axis':['cho','jung','jong'][axes[0]],'split':'test'})
    return result


def create_freeze(data,verifier,baseline,path,acceptance_pair_ids=None,acceptance_cases=None):
    path=Path(path)
    if path.exists():raise FileExistsError(f'Freeze exists: {path}')
    metadata=load_definition(data)
    _,v=load_bundle(verifier,require_verifier=True);_,b=load_bundle(baseline)
    if b['model_kind']!='legacy_recognizer':raise DataError('Comparison requires a recognition baseline')
    for bundle in [v,b]:
        if bundle['provenance']['dataset_definition_sha256']!=metadata['definition_sha256']:
            raise DataError('Model was not trained from this dataset definition')
    pairs=list(read_jsonl(Path(data)/'test_pairs.jsonl'));lookup={p['pair_id']:p for p in pairs}
    if acceptance_cases is None:
        chosen=acceptance_pair_ids if acceptance_pair_ids is not None else metadata['acceptance_pair_ids']
        if any(p not in lookup or lookup[p]['category']!='near_negative' for p in chosen):raise DataError('Invalid fixed cases')
        acceptance_cases=[lookup[p] for p in chosen]
    fixed=acceptance_pairs(acceptance_cases,list(read_jsonl(Path(data)/'images.jsonl')),metadata['supported_characters'])
    if len(fixed)<30 or len({p['pair_id'] for p in fixed})!=len(fixed):raise DataError('At least 30 unique fixed counterfactual cases required')
    if len({p['image_id'] for p in fixed})!=len(fixed):raise DataError('Fixed cases must use distinct images')
    if {p['near_axis'] for p in fixed}!={'cho','jung','jong'}:raise DataError('Fixed cases must cover all components')
    frozen={'schema_version':1,'dataset_id':metadata['dataset_id'],'dataset_definition_sha256':metadata['definition_sha256'],
            'test_pair_sha256':metadata['manifests']['test_pairs.jsonl'],
            'verifier':{'model_version':v['model_version'],'file_sha256':file_digest(verifier)},
            'baseline':{'model_version':b['model_version'],'file_sha256':file_digest(baseline)},
            'acceptance_cases':fixed,'inference_code_sha256':inference_code_digest(),
            'cpu_requirements_sha256':file_digest('requirements-lock.txt'),'evaluation_runtime':cpu_runtime()}
    frozen['freeze_id']='freeze1-'+digest_value(frozen)
    path.parent.mkdir(parents=True,exist_ok=True);write_json(path,frozen)
    return frozen


def subset_split(split,indices):
    indices=np.asarray(indices,dtype=np.int64);old=np.unique(split['image_indices'][indices])
    remap={int(value):i for i,value in enumerate(old)}
    images=[]
    for record in split['images']:
        if record['cache_index'] in remap:
            r={**record,'cache_index':remap[record['cache_index']]};images.append(r)
    pairs=[split['pairs'][int(i)] for i in indices]
    return {'metadata':split['metadata'],'pixels':np.array(split['pixels'][old],copy=True),'images':images,
            'image_map':{r['image_id']:r for r in images},'pairs':pairs,
            'image_indices':np.array([remap[int(i)] for i in split['image_indices'][indices]],np.int64),
            'expected_indices':split['expected_indices'][indices],'targets':split['targets'][indices]}


def roundtrip_check(path,split,count=1000):
    if len(split['pairs'])<count:raise QualityError('Not enough fixed pairs for roundtrip acceptance')
    sample=subset_split(split,np.arange(count))
    first,bundle=load_bundle(path,require_verifier=True);before,_=score_dataset(first,sample)
    second,_=load_bundle(path,require_verifier=True);after,_=score_dataset(second,sample)
    threshold=bundle['decision']['threshold']
    return {'count':count,'same_decisions':int(((before>=threshold)==(after>=threshold)).sum()),
            'model_version':bundle['model_version'],'pair_ids':[p['pair_id'] for p in sample['pairs']]}


@contextmanager
def final_ledger(data,split,freeze):
    """Any overlapping final images/source files forbid selection of new models."""
    path=Path(data).resolve().parent/'evaluation-ledger.json'
    lock=path.with_suffix('.lock')
    with lock.open('a+') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        ledger=json.loads(path.read_text()) if path.exists() else {'schema_version':1,'runs':[]}
        images={r['normalized_sha256'] for r in split['images'] if r['kind']=='handwritten'}
        sources={r['source_ref']['file_sha256'] for r in split['images'] if r['kind']=='handwritten'}
        key=freeze['freeze_id']
        prior=None
        for record in ledger['runs']:
            overlap=images.intersection(record['test_image_hashes']) or sources.intersection(record['test_source_hashes'])
            if overlap and record['freeze_id']!=key:
                raise DataError('Final data already used for another frozen experiment; independent evaluation data required')
            if record['freeze_id']==key:prior=record
        if prior is None:
            prior={'freeze_id':key,'test_image_hashes':sorted(images),'test_source_hashes':sorted(sources),'status':'started'}
            ledger['runs'].append(prior);write_json(path,ledger)
        try:
            yield prior
        finally:
            write_json(path,ledger)
            fcntl.flock(stream,fcntl.LOCK_UN)


def _check_freeze(args,metadata,verifier,baseline):
    frozen=json.loads(Path(args.freeze).read_text());identity={k:v for k,v in frozen.items() if k!='freeze_id'}
    if frozen.get('schema_version')!=1 or frozen.get('freeze_id')!='freeze1-'+digest_value(identity):raise DataError('Invalid freeze identity')
    if frozen['dataset_definition_sha256']!=metadata['definition_sha256'] or frozen['test_pair_sha256']!=metadata['manifests']['test_pairs.jsonl']:
        raise DataError('Frozen data differs')
    if frozen['inference_code_sha256']!=inference_code_digest() or frozen['cpu_requirements_sha256']!=file_digest('requirements-lock.txt'):
        raise DataError('Frozen inference implementation/runtime differs')
    if frozen['evaluation_runtime']!=cpu_runtime():raise DataError('Frozen CPU evaluation environment differs')
    for name,path,bundle in [('verifier',args.verifier,verifier),('baseline',args.baseline,baseline)]:
        if frozen[name]['model_version']!=bundle['model_version'] or frozen[name]['file_sha256']!=file_digest(path):
            raise DataError('Frozen model differs')
        if bundle['provenance']['dataset_definition_sha256']!=metadata['definition_sha256']:raise DataError('Model/data provenance mismatch')
    return frozen


def evaluate(args):
    out=Path(args.out)
    if out.exists():raise FileExistsError(f'Output exists: {out}')
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        try:torch.set_num_interop_threads(1)
        except RuntimeError:pass
    metadata=load_definition(args.data)
    verifier,v=load_bundle(args.verifier,require_verifier=True);baseline,b=load_bundle(args.baseline)
    if b['model_kind']!='legacy_recognizer':raise DataError('Invalid comparison kind')
    frozen=_check_freeze(args,metadata,v,b)
    # Loading raw final pixels is deferred until all preflight identities match.
    split=load_split(args.data,'test')
    chosen=acceptance_pairs(frozen['acceptance_cases'],split['images'],metadata['supported_characters'])
    if len(chosen)<30 or len({p['image_id'] for p in chosen})!=len(chosen) or {p['near_axis'] for p in chosen}!={'cho','jung','jong'}:
        raise DataError('Invalid frozen acceptance cases')
    char_indices={c:i for i,c in enumerate(metadata['supported_characters'])}
    fixed={**split,'pairs':chosen,'image_indices':np.array([split['image_map'][p['image_id']]['cache_index'] for p in chosen],np.int64),
           'expected_indices':np.array([char_indices[p['expected_char']] for p in chosen],np.int64),'targets':np.zeros(len(chosen),np.float32)}
    fixed=subset_split(fixed,np.arange(len(chosen)))
    threshold=v['decision']['threshold']
    with final_ledger(args.data,split,frozen) as ledger:
        scores,_=score_dataset(verifier,split)
        baseline_scores,strict=score_dataset(baseline,split)
        detailed=detailed_metrics(scores,split['pairs'],threshold,metadata['supported_characters'])
        comparison=detailed_metrics(baseline_scores,split['pairs'],.5,metadata['supported_characters'],strict)
        fixed_scores,_=score_dataset(verifier,fixed)
        positives={p['image_id']:i for i,p in enumerate(split['pairs']) if p['category']=='positive'}
        cases=[];axes={axis:0 for axis in ['cho','jung','jong']}
        for i,pair in enumerate(chosen):
            j=positives[pair['image_id']];negative=fixed_scores[i]
            passed=bool(scores[j]>=threshold and negative<threshold and scores[j]>negative)
            cases.append({'pair_id':pair['pair_id'],'image_id':pair['image_id'],'expected_char':pair['expected_char'],
                          'actual_label':split['image_map'][pair['image_id']]['label'],'axis':pair['near_axis'],
                          'positive_score':float(scores[j]),'negative_score':float(negative),'passed':passed})
            axes[pair['near_axis']]+=1
        restore=roundtrip_check(args.verifier,split)
        summary=detailed['summary'];counts=summary['counts'];characters=metadata['supported_characters']
        checks={'data_counts':bool(metadata['acceptance_counts_ready'] and all(counts.get(c,0)>=1000 for c in ['positive','near_negative','normal_negative'])),
                'character_coverage':all(detailed['by_character'][c]['counts'].get(category,0)>0 for c in characters for category in ['positive','near_negative','normal_negative']),
                'positive_acceptance':summary['positive_accept_rate'] is not None and summary['positive_accept_rate']>=.95,
                'near_false_acceptance':summary['near_false_accept_rate'] is not None and summary['near_false_accept_rate']<=.05,
                'normal_false_acceptance':summary['normal_false_accept_rate'] is not None and summary['normal_false_accept_rate']<=.01,
                'counterfactual_30':len(cases)>=30 and all(c['passed'] for c in cases) and all(axes.values()),
                'blank_100':summary['blank_images']>=100 and summary['blank_any_character_accept_rate']==0,
                'restore_1000':restore['count']>=1000 and restore['same_decisions']==restore['count'],
                'baseline_comparison':strict is not None and len(strict)==len(scores),
                'test_integrity':True}
        checks={k:bool(value) for k,value in checks.items()}
        assert set(checks)==REPORT_CHECKS
        report={'schema_version':1,'status':'passed' if all(checks.values()) else 'failed',
                'model_version':v['model_version'],'baseline_version':b['model_version'],'threshold':threshold,
                'dataset_id':metadata['dataset_id'],'dataset_definition_sha256':metadata['definition_sha256'],
                'test_pair_sha256':metadata['manifests']['test_pairs.jsonl'],'freeze_id':frozen['freeze_id'],
                'verifier':detailed,'baseline':comparison,'checks':checks,
                'counterfactual':{'count':len(cases),'passed':sum(c['passed'] for c in cases),'axes':axes,'cases':cases},
                'restore':restore,'audit':metadata['audit'],'runtime':cpu_runtime(),
                'acceptance_counts_ready':metadata['acceptance_counts_ready'],
                'integrity':{'source_digests_verified':True,'frozen_model_digests_verified':True,'split_overlap_count':0},
                'limitations':{'writer_independence':metadata['writer_independence'],
                               'application_handwriting':'not_evaluated','all_11172_syllables':'not_claimed'}}
        report['checks']=report_checks(report,characters)
        report['status']='passed' if all(report['checks'].values()) else 'failed'
        checks=report['checks']
        report['report_id']='rep1-'+digest_value(report)
        out.mkdir(parents=True)
        write_json(out/'report.json',report)
        lines=['# Final verification report','',f"Status: **{report['status']}**",'',f"Model: `{v['model_version']}`",'',
               f"Characters: {len(characters)}; writer independence: {metadata['writer_independence']}",
               '', '| Metric | Verifier | Recognition baseline |','| --- | ---: | ---: |']
        for field in ['positive_accept_rate','near_false_accept_rate','normal_false_accept_rate','blank_any_character_accept_rate']:
            a=summary[field];c=comparison['summary'][field]
            lines.append(f'| {field} | {a:.6%} | {c:.6%} |' if a is not None and c is not None else f'| {field} | {a} | {c} |')
        lines+=['','## Acceptance checks','']+[f'- {key}: {value}' for key,value in checks.items()]
        lines+=['',f"Counterfactual: {report['counterfactual']['passed']}/{len(cases)}; restore: {restore['same_decisions']}/{restore['count']}.",
                '', 'All class counts, macro averages and immutable identifiers are in report.json.',
                'CPU latency is evaluated separately. Practical app inputs and unknown-writer generalization remain unmeasured.']
        (out/'report.md').write_text('\n'.join(lines)+'\n')
        evaluated=copy.deepcopy(v);evaluated['evaluation']={'status':report['status'],'report_id':report['report_id'],
                                                           'report_sha256':digest_value(report),'report':report}
        save_bundle(out/'verifier.pt',evaluated)
        ledger['status']='completed';ledger['report_id']=report['report_id']
    if report['status']!='passed':raise QualityError('Final acceptance failed; report preserved; do not tune on this final set')
    return {'out':str(out),'report_id':report['report_id'],'model_version':v['model_version'],'quality_status':report['status']}


def _benchmark(args):
    import httpx
    out=Path(args.out)
    if out.exists():raise FileExistsError(f'Output exists: {out}')
    if args.count<1 or args.warmup<0:raise DataError('Invalid benchmark counts')
    out.mkdir(parents=True)
    runtime_path=Path(getattr(args,'runtime_report','reports/server-runtime.json'))
    if not runtime_path.is_file():
        write_json(out/'report.json',{'status':'incomparable','reason':'Missing server runtime attestation'})
        raise QualityError('Server runtime attestation is required for the CPU-reference benchmark')
    runtime=json.loads(runtime_path.read_text())
    try:os.kill(runtime['pid'],0)
    except (OSError,KeyError,TypeError) as error:raise QualityError('Runtime attestation refers to no live process') from error
    split=load_split(args.data,'test');pairs=split['pairs']
    payloads=[]
    for i in range(args.count):
        pair=pairs[i%len(pairs)];r=split['image_map'][pair['image_id']]
        image=Image.fromarray(split['pixels'][r['cache_index']])
        # Include normal cropped images plus larger accepted PNG/JPEG inputs.
        large=i%10 in (8,9)
        if large:image=image.resize((512,512) if i%10==8 else (2048,2048),Image.Resampling.NEAREST)
        jpeg=i%10==9;buffer=io.BytesIO();image.save(buffer,format='JPEG' if jpeg else 'PNG')
        payloads.append((buffer.getvalue(),pair['expected_char'],'image/jpeg' if jpeg else 'image/png'))
    inputs_digest=digest_value([[__import__('hashlib').sha256(raw).hexdigest(),expected,mime] for raw,expected,mime in payloads])
    times=[];error=None;version=None
    with httpx.Client(base_url=args.url,timeout=30) as client:
        metadata=client.get('/metadata');metadata.raise_for_status();meta=metadata.json();version=meta['model_version']
        if version!=runtime['model_version'] or meta['supported_characters']!=split['metadata']['supported_characters']:
            raise DataError('Benchmark server model/data identity mismatch')
        for i in range(args.warmup+args.count):
            raw,expected,mime=payloads[i%len(payloads)]
            start=time.perf_counter()
            try:
                response=client.post('/verify',files={'file':('sample.jpg' if mime=='image/jpeg' else 'sample.png',raw,mime)},data={'expected_char':expected})
                response.raise_for_status();result=response.json()
                if (result['model_version']!=version or result['expected_char']!=expected
                    or result['threshold']!=meta['threshold']
                    or any(type(result[k]) not in (float,int) or not math.isfinite(result[k]) or not 0<=result[k]<=1 for k in ['score','threshold'])
                    or result['correct'] is not (result['score']>=result['threshold'])):
                    raise DataError('Benchmark decision contract mismatch')
                elapsed=time.perf_counter()-start
                if i>=args.warmup:times.append(elapsed)
            except Exception as exc:
                error=f'{type(exc).__name__}: {exc}';break
    reference=(runtime.get('ready') is True and runtime.get('device')=='cpu' and runtime.get('workers')==1
               and runtime.get('intra_threads')==1 and runtime.get('interop_threads')==1
               and runtime.get('cpu_model','').startswith('AMD Ryzen 7 9800X3D')
               and runtime.get('platform','').startswith('Linux') and runtime.get('machine')=='x86_64' and runtime.get('python','').startswith('3.11.')
               and runtime.get('torch')=='2.6.0+cpu'
               and runtime.get('requirements_lock_sha256')==file_digest('requirements-lock.txt'))
    under=sum(t<=1 for t in times);complete=len(times)==args.count and error is None
    passed=reference and complete and args.count>=1000 and args.warmup>=20 and under/args.count>=.95
    report={'status':'passed' if passed else 'failed' if reference else 'incomparable',
            'model_version':version,'runtime':runtime,'input_sha256':inputs_digest,'warmup':args.warmup,
            'requested_count':args.count,'completed_count':len(times),'seconds':times,
            'within_one_second':under,'within_one_second_rate':under/args.count,
            'p50_seconds':float(np.percentile(times,50)) if times else None,
            'p95_seconds':float(np.percentile(times,95)) if times else None,'reference_environment':reference,
            'all_requests_succeeded':complete,'error':error,
            'input_mix':{'64_png':args.count-sum(i%10 in (8,9) for i in range(args.count)),
                         '512_png':sum(i%10==8 for i in range(args.count)),
                         '2048_jpeg':sum(i%10==9 for i in range(args.count))}}
    write_json(out/'report.json',report)
    (out/'report.md').write_text('# CPU HTTP benchmark\n\n'+json.dumps({k:v for k,v in report.items() if k!='seconds'},ensure_ascii=False,indent=2)+'\n')
    if not passed:raise QualityError('CPU benchmark failed or environment is not comparable; report saved')
    return {'out':str(out),'model_version':version,'p95_seconds':report['p95_seconds'],'within_one_second_rate':report['within_one_second_rate']}


def benchmark(args):
    """Retain failure evidence even when preflight or HTTP setup fails."""
    out=Path(args.out)
    existed=out.exists()
    try:
        return _benchmark(args)
    except Exception as error:
        if not existed and out.is_dir():
            report_path=out/'report.json'
            if not report_path.exists():
                write_json(report_path,{'status':'failed','error':f'{type(error).__name__}: {error}',
                                       'requested_count':args.count,'warmup':args.warmup,'completed_count':0})
            if not (out/'report.md').exists():
                (out/'report.md').write_text('# CPU HTTP benchmark failure\n\n'+report_path.read_text())
        raise
