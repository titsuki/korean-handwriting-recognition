"""Training consumes train/validation only, with CPU-reference calibration."""
import copy
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .artifacts import create_bundle,save_bundle
from .data import DataError,QualityError,file_digest,load_definition,load_split,write_json
from .evaluation import score_dataset,select_threshold
from .hangul import decompose
from .model import ConditionalHangulVerifier,set_backbone_frozen


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def augment_batch(x):
    # Preserve white padding instead of introducing gray/black frame cues.
    n=len(x);angles=(torch.rand(n,device=x.device)*2-1)*(5*math.pi/180)
    shifts=(torch.rand(n,2,device=x.device)*2-1)*.05
    affine=torch.zeros(n,2,3,device=x.device)
    affine[:,0,0]=angles.cos();affine[:,0,1]=-angles.sin()
    affine[:,1,0]=angles.sin();affine[:,1,1]=angles.cos();affine[:,:,2]=shifts
    grid=F.affine_grid(affine,x.shape,align_corners=False)
    return F.grid_sample(x-1,grid,padding_mode='zeros',align_corners=False)+1


def pair_matrix(split,device):
    grouped=[[] for _ in range(len(split['pixels']))]
    for image,expected,target in zip(split['image_indices'],split['expected_indices'],split['targets']):
        grouped[int(image)].append((int(expected),float(target)))
    width=max(map(len,grouped));expected=np.zeros((len(grouped),width),np.int64)
    targets=np.zeros_like(expected,dtype=np.float32);valid=np.zeros_like(expected,dtype=bool)
    for i,items in enumerate(grouped):
        for j,(e,t) in enumerate(items):expected[i,j]=e;targets[i,j]=t;valid[i,j]=True
    return tuple(torch.from_numpy(a).to(device) for a in [expected,targets,valid])


def baseline_training_indices(split):
    return np.array(sorted({r['cache_index'] for r in split['images'] if r['label'] is not None}),dtype=np.int64)


class ReferenceScorer:
    def __init__(self,data,mode,device):
        self.process=None;self.split=None;self.model=None
        # Keep the venv entry point: resolving this symlink loses pyvenv.cfg.
        cpu_python=Path('.venv/bin/python').absolute()
        if device.type=='cuda' and cpu_python.exists() and cpu_python!=Path(sys.executable).resolve():
            self.process=subprocess.Popen([str(cpu_python),'-u','-m','hangul_verifier.validation_worker',
                                           '--data',str(Path(data).resolve()),'--mode',mode],
                                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
            message=self.process.stdout.readline()
            if not message or not json.loads(message).get('ready'):raise DataError('CPU validation worker failed to start')
        else:
            self.split=load_split(data,'validation')
            self.model=ConditionalHangulVerifier(pretrained=False) if mode=='verifier' else _baseline(False)
        self.mode=mode

    def score(self,path):
        if self.process:
            self.process.stdin.write(json.dumps({'weights':str(Path(path).resolve())})+'\n');self.process.stdin.flush()
            line=self.process.stdout.readline()
            if not line:raise DataError(f'CPU validation worker terminated ({self.process.poll()})')
            reply=json.loads(line)
            if not reply.get('ok'):raise DataError(f'CPU validation failed: {reply.get("error")}')
            return reply
        state=torch.load(path,map_location='cpu',weights_only=True);self.model.load_state_dict(state,strict=True)
        scores,strict=score_dataset(self.model,self.split,'cpu')
        if self.mode=='verifier':
            threshold,summary=select_threshold(scores,self.split['pairs']);return {'threshold':threshold,'metrics':summary}
        return {'part_mean_accuracy':_part_accuracy(self.model,self.split)}

    def close(self):
        if self.process:
            try:
                self.process.stdin.write('{"stop":true}\n');self.process.stdin.flush();self.process.stdin.close()
                self.process.wait(timeout=15)
            except (BrokenPipeError,subprocess.TimeoutExpired):self.process.terminate();self.process.wait(timeout=10)


def _baseline(pretrained):
    from mobilenet_contrastive_choseong_jung_jong import MobileNetMultiHead
    from torchvision.models import MobileNet_V3_Small_Weights
    return MobileNetMultiHead(19,21,28,128,weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)


@torch.inference_mode()
def _part_accuracy(model,split):
    model.eval();rows=[r for r in split['images'] if r['label'] is not None]
    correct=0;total=0
    for start in range(0,len(rows),256):
        part=rows[start:start+256];indices=[r['cache_index'] for r in part]
        x=torch.from_numpy(np.array(split['pixels'][indices,None],copy=True)).float().div_(127.5).sub_(1)
        prediction=torch.stack([p.argmax(1) for p in model(x)],1)
        gold=torch.tensor([decompose(r['label']) for r in part]);correct+=int((prediction==gold).sum());total+=gold.numel()
    return correct/total


def train(args):
    if args.epochs<1 or args.batch<2 or not math.isfinite(args.lr) or args.lr<=0:raise DataError('Invalid training hyperparameters')
    out=Path(args.out)
    if out.exists():raise FileExistsError(f'Output exists: {out}')
    metadata=load_definition(args.data)
    source=load_split(args.data,'train')  # deliberately never loads final test
    device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise DataError('CUDA is not available')
    seed_all(args.seed);torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    pretrained=args.initialization=='imagenet'
    model=ConditionalHangulVerifier(pretrained=pretrained) if args.mode=='verifier' else _baseline(pretrained)
    model=model.to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    characters=metadata['supported_characters'];components=torch.tensor([decompose(c) for c in characters],device=device)
    # Keep the corpus in host RAM: training memory must not scale with corpus
    # size on the shared GPU. Transfer only one selected minibatch at a time.
    pixels=torch.from_numpy(np.array(source['pixels'],copy=True))
    if args.mode=='verifier':
        expected,targets,valid=pair_matrix(source,device)
        positives=float(targets[valid].sum());negatives=int(valid.sum())-positives
    else:
        positives=float(len(baseline_training_indices(source)))
        negatives=sum(not p['target'] for p in source['pairs'])
    if not positives or negatives<=0:raise DataError('Training requires positive and negative examples')
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives/positives,device=device),reduction='none')
    labels=torch.full((len(pixels),),-1,device=device,dtype=torch.long)
    char_indices={c:i for i,c in enumerate(characters)}
    for r in source['images']:
        if r['label'] is not None:labels[r['cache_index']]=char_indices[r['label']]
    eligible=torch.arange(len(pixels),device=device) if args.mode=='verifier' else torch.from_numpy(baseline_training_indices(source)).to(device)
    out.mkdir(parents=True);(out/'checkpoints').mkdir()
    lock=Path('requirements-lock.txt') if device.type=='cpu' else Path('artifacts/runtime-gpu/requirements-lock.txt')
    if not lock.is_file():raise DataError(f'Dependency lock missing: {lock}')
    provenance={'dataset_id':metadata['dataset_id'],'dataset_definition_sha256':metadata['definition_sha256'],
                'pair_sha256':{s:metadata['manifests'][f'{s}_pairs.jsonl'] for s in ['train','validation','test']},
                'dependency_lock_sha256':file_digest(lock),'validation_dependency_lock_sha256':file_digest('requirements-lock.txt'),
                'seed':args.seed,'training':{'epochs':args.epochs,'batch':args.batch,'lr':args.lr,'weight_decay':.01,
                'initialization':args.initialization,'augmentation':{'rotation_degrees':5,'translation_fraction':.05},
                'positive_pairs':int(positives),'negative_pairs':int(negatives),'pos_weight':negatives/positives,
                'torch':str(torch.__version__),'device':str(device),'validation_runtime':'cpu-reference',
                'image_storage':'cpu-batch-transfer'}}
    provenance['training']['loss']=({'name':'bce_with_logits','pos_weight':negatives/positives}
                                    if args.mode=='verifier' else
                                    {'name':'component_ce_plus_triplet','ce_weight':.7,'triplet_weight':.3,'margin':.2})
    scorer=ReferenceScorer(args.data,args.mode,device)
    history=[];best_rank=None;best_bundle=None;start=time.perf_counter()
    try:
        for epoch in range(1,args.epochs+1):
            model.train();set_backbone_frozen(model,pretrained and epoch<=2)
            order=eligible[torch.randperm(len(eligible),device=device)];loss_total=0
            for index in order.split(args.batch):
                optimizer.zero_grad(set_to_none=True)
                x=augment_batch(pixels[index.cpu(),None].to(device).float().div_(127.5).sub_(1))
                if args.mode=='verifier':
                    image=model.encode(x);e=expected[index];mask=valid[index]
                    logits=model.score(image[:,None].expand(-1,e.shape[1],-1).reshape(-1,128),components[e].reshape(-1,3)).reshape(e.shape)
                    loss=(loss_fn(logits,targets[index])*mask).sum()/mask.sum()
                else:
                    from mobilenet_contrastive_choseong_jung_jong import BatchHardTripletLoss
                    predictions,embedding=model(x,return_emb=True);gold=components[labels[index]]
                    ce=sum(F.cross_entropy(p,gold[:,i]) for i,p in enumerate(predictions))
                    loss=.7*ce+.3*BatchHardTripletLoss(.2)(embedding,labels[index])
                if not torch.isfinite(loss):raise DataError('Nonfinite training loss')
                loss.backward();optimizer.step();loss_total+=float(loss.detach())*len(index)
            state_path=out/'checkpoints'/f'epoch-{epoch:03d}-state.pt'
            state={k:v.detach().cpu() for k,v in model.state_dict().items()};torch.save(state,state_path)
            validation=scorer.score(state_path)
            threshold=validation.get('threshold')
            if args.mode=='verifier':
                m=validation['metrics'];feasible=m['feasible']
                rank=(1,m['positive_accept_rate'],-m['near_false_accept_rate'],-m['normal_false_accept_rate'],threshold,-epoch) if feasible else (0,m['near_auc'],m['normal_auc'],-loss_total/len(order),0,-epoch)
            else:rank=(validation['part_mean_accuracy'],-epoch)
            entry={'epoch':epoch,'loss':loss_total/len(order),'validation':validation,'elapsed_seconds':time.perf_counter()-start}
            history.append(entry)
            if best_rank is None or rank>best_rank:
                best_rank=rank
                details=copy.deepcopy(provenance);details['training']['selected_epoch']=epoch
                best_bundle=create_bundle(model,characters,threshold,details,
                                          kind='conditional_verifier' if args.mode=='verifier' else 'legacy_recognizer')
                # Persist each new best independently; existing checkpoints never change.
                save_bundle(out/'checkpoints'/f'best-{epoch:03d}.pt',best_bundle)
            write_json(out/'training.json',{'mode':args.mode,'history':history,'provenance':provenance,
                                           'selected_epoch':best_bundle['provenance']['training']['selected_epoch']})
            print(json.dumps({'event':'epoch','mode':args.mode,'seed':args.seed,**entry},allow_nan=False),file=sys.stderr,flush=True)
    finally:scorer.close()
    if args.mode=='verifier' and best_bundle['decision']['threshold'] is None:
        save_bundle(out/'diagnostic.pt',best_bundle)
        raise QualityError('No validation threshold met all constraints; diagnostic model saved')
    filename='calibrated.pt' if args.mode=='verifier' else 'baseline.pt'
    save_bundle(out/filename,best_bundle)
    return {'out':str(out),'bundle':str(out/filename),'model_version':best_bundle['model_version'],
            'selected_epoch':best_bundle['provenance']['training']['selected_epoch']}
