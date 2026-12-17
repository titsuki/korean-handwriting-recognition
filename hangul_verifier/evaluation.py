"""Scores and decisions are separate; thresholds are fitted on validation only."""
from collections import Counter,defaultdict
import math
from pathlib import Path

import numpy as np
import torch

from .data import CATEGORIES,DataError,QualityError
from .hangul import decompose
from .model import ConditionalHangulVerifier


def _validated(scores,pairs):
    scores=np.asarray(scores,dtype=np.float32)
    if scores.ndim!=1 or len(scores)!=len(pairs) or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
        raise DataError('Invalid/nonfinite probability-like scores')
    return scores,np.array([p['category'] for p in pairs])


def rank_auc(positive,negative):
    positive=np.asarray(positive);negative=np.asarray(negative)
    if not len(positive) or not len(negative):return None
    values=np.r_[positive,negative];labels=np.r_[np.ones(len(positive),np.int64),np.zeros(len(negative),np.int64)]
    order=np.argsort(values,kind='stable');values,labels=values[order],labels[order]
    starts=np.r_[0,np.flatnonzero(values[1:]!=values[:-1])+1]
    counts=np.diff(np.r_[starts,len(values)]);pos=np.add.reduceat(labels,starts);neg=counts-pos
    before=np.cumsum(neg)-neg
    return float(np.sum(pos*(before+.5*neg))/(len(positive)*len(negative)))


def score_summary(scores,pairs,threshold,decisions=None):
    scores,categories=_validated(scores,pairs)
    if type(threshold) not in (float,int) or not math.isfinite(threshold) or not 0<=threshold<=1:raise DataError('Invalid threshold')
    accepted=(scores>=threshold) if decisions is None else np.asarray(decisions,dtype=bool)
    if accepted.shape!=scores.shape:raise DataError('Invalid decisions')
    def rate(category,mask=None):
        m=categories==category
        if mask is not None:m&=mask
        return float(accepted[m].mean()) if m.any() else None
    result={'positive_accept_rate':rate('positive'),'near_false_accept_rate':rate('near_negative'),
            'normal_false_accept_rate':rate('normal_negative'),'blank_false_accept_rate':rate('blank_negative'),
            'counts':dict(Counter(categories)),'near_auc':rank_auc(scores[categories=='positive'],scores[categories=='near_negative']),
            'normal_auc':rank_auc(scores[categories=='positive'],scores[categories=='normal_negative'])}
    result['decisions']={c:{'count':int((categories==c).sum()),
                              'accepted':int(accepted[categories==c].sum()),
                              'rejected':int((~accepted[categories==c]).sum())} for c in CATEGORIES}
    result['positive_reject_rate']=None if result['positive_accept_rate'] is None else 1-result['positive_accept_rate']
    blanks=defaultdict(bool)
    for pair,decision in zip(pairs,accepted):
        if pair['category']=='blank_negative':blanks[pair['image_id']]|=bool(decision)
    result['blank_images']=len(blanks)
    result['blank_any_character_accept_rate']=float(np.mean(list(blanks.values()))) if blanks else None
    return result


def select_threshold(scores,pairs,near_limit=.03):
    scores,categories=_validated(scores,pairs)
    groups={category:np.sort(scores[categories==category]) for category in CATEGORIES}
    if any(not len(group) for group in groups.values()):raise QualityError('Validation has an empty score category')
    candidates=np.unique(np.r_[np.float32(0),scores,np.float32(1)])
    rates={c:(len(values)-np.searchsorted(values,candidates,side='left'))/len(values) for c,values in groups.items()}
    ok=np.flatnonzero((rates['positive']>=.95)&(rates['near_negative']<=near_limit)
                      &(rates['normal_negative']<=.01)&(candidates>groups['blank_negative'].max()))
    if len(ok):
        best=max(ok,key=lambda i:(rates['positive'][i],-rates['near_negative'][i],-rates['normal_negative'][i],candidates[i]))
        threshold=float(candidates[best]);feasible=True
    else:
        threshold=float(groups['positive'][math.floor(.05*len(groups['positive']))]);feasible=False
    summary=score_summary(scores,pairs,threshold)
    summary.update({'feasible':feasible,'diagnostic_threshold':threshold,'validation_near_limit':near_limit})
    return threshold if feasible else None,summary


@torch.inference_mode()
def score_dataset(model,split,device='cpu',batch=256):
    device=torch.device(device);model=model.to(device);model.eval()
    is_verifier=isinstance(model,ConditionalHangulVerifier)
    size=len(split['pixels']);width=128 if is_verifier else 68
    features=torch.empty((size,width),dtype=torch.float32,device=device)
    strict_parts=torch.empty((size,3),dtype=torch.long,device=device) if not is_verifier else None
    for start in range(0,size,batch):
        pixels=np.array(split['pixels'][start:start+batch],copy=True)
        x=torch.from_numpy(pixels[:,None]).to(device).float().div_(127.5).sub_(1)
        if is_verifier:features[start:start+len(x)]=model.encode(x)
        else:
            logits=model(x)
            features[start:start+len(x)]=torch.cat([part.softmax(1) for part in logits],dim=1)
            strict_parts[start:start+len(x)]=torch.stack([part.argmax(1) for part in logits],dim=1)
    characters=split['metadata']['supported_characters'];parts=torch.tensor([decompose(c) for c in characters],device=device)
    image_indices=torch.from_numpy(split['image_indices']).to(device)
    expected_indices=torch.from_numpy(split['expected_indices']).to(device)
    output=np.empty(len(image_indices),np.float32);strict=np.empty(len(image_indices),bool) if not is_verifier else None
    for start in range(0,len(image_indices),8192):
        images=image_indices[start:start+8192];expected=parts[expected_indices[start:start+8192]]
        if is_verifier:scores=model.score(features[images],expected).sigmoid()
        else:
            probabilities=features[images]
            scores=probabilities.gather(1,expected[:,0,None]).squeeze(1)
            scores*=probabilities.gather(1,expected[:,1,None]+19).squeeze(1)
            scores*=probabilities.gather(1,expected[:,2,None]+40).squeeze(1)
            strict[start:start+len(images)]=(strict_parts[images]==expected).all(1).cpu().numpy()
        output[start:start+len(images)]=scores.cpu().numpy()
    _validated(output,split['pairs'])
    return output,strict


def detailed_metrics(scores,pairs,threshold,characters,decisions=None):
    summary=score_summary(scores,pairs,threshold,decisions)
    scores=np.asarray(scores);accepted=scores>=threshold if decisions is None else np.asarray(decisions)
    expected=np.array([p['expected_char'] for p in pairs]);by_character={}
    for char in characters:
        mask=expected==char
        by_character[char]=score_summary(scores[mask],[p for p,m in zip(pairs,mask) if m],threshold,accepted[mask])
    fields=['positive_accept_rate','positive_reject_rate','near_false_accept_rate','normal_false_accept_rate','blank_false_accept_rate']
    macro={field:float(np.mean([r[field] for r in by_character.values() if r[field] is not None]))
           if any(r[field] is not None for r in by_character.values()) else None for field in fields}
    axes={}
    for axis in ['cho','jung','jong']:
        mask=np.array([p['category']=='near_negative' and p['near_axis']==axis for p in pairs])
        axes[axis]={'count':int(mask.sum()),'false_accept_rate':float(accepted[mask].mean()) if mask.any() else None}
    return {'summary':summary,'by_character':by_character,'macro':macro,'near_axes':axes}


def evaluate(args):
    from .reporting import evaluate as run
    return run(args)


def benchmark(args):
    from .reporting import benchmark as run
    return run(args)
