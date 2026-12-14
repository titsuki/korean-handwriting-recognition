"""Persistent CPU-reference scorer for training in a separate GPU environment.

Private line-delimited JSON protocol; all scoring uses the shared implementation.
"""
import argparse
import json
import sys

import numpy as np
import torch

from .data import load_split
from .evaluation import score_dataset,select_threshold
from .hangul import decompose
from .model import ConditionalHangulVerifier


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',required=True);parser.add_argument('--mode',required=True)
    args=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    split=load_split(args.data,'validation')
    if args.mode=='verifier':model=ConditionalHangulVerifier(pretrained=False)
    else:
        from mobilenet_contrastive_choseong_jung_jong import MobileNetMultiHead
        model=MobileNetMultiHead(19,21,28,128,weights=None)
    print(json.dumps({'ready':True,'torch':str(torch.__version__)}),flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        if request.get('stop'):break
        try:
            state=torch.load(request['weights'],map_location='cpu',weights_only=True)
            model.load_state_dict(state,strict=True)
            scores,strict=score_dataset(model,split,'cpu')
            if args.mode=='verifier':
                threshold,summary=select_threshold(scores,split['pairs'])
                result={'threshold':threshold,'metrics':summary}
            else:
                # Preserve the old model's epoch-selection objective.
                ids=np.array([r['cache_index'] for r in split['images'] if r['label'] is not None])
                gold=np.array([decompose(r['label']) for r in split['images'] if r['label'] is not None])
                predictions=[]
                with torch.inference_mode():
                    for start in range(0,len(ids),256):
                        x=torch.from_numpy(np.array(split['pixels'][ids[start:start+256],None],copy=True)).float().div_(127.5).sub_(1)
                        predictions.append(torch.stack([p.argmax(1) for p in model(x)],1).numpy())
                result={'part_mean_accuracy':float((np.concatenate(predictions)==gold).mean())}
            print(json.dumps({'ok':True,**result},allow_nan=False),flush=True)
        except Exception as error:
            print(json.dumps({'ok':False,'error':str(error)}),flush=True)


if __name__=='__main__':main()
