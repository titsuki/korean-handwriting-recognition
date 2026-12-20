"""Dataset, training, export and evaluation commands."""
import argparse
import json
from pathlib import Path
import sys
import traceback


def parser():
    p=argparse.ArgumentParser(description='Conditional Hangul verification')
    subs=p.add_subparsers(dest='command',required=True)
    prep=subs.add_parser('prepare',help='Index, split and audit labeled images')
    prep.add_argument('--train-dir',nargs='+',required=True,type=Path)
    prep.add_argument('--test-dir',nargs='+',required=True,type=Path)
    prep.add_argument('--validation-fraction',type=float,default=.1)
    prep.add_argument('--seed',type=int,default=42)
    prep.add_argument('--provenance',type=Path)
    prep.add_argument('--image-manifest',type=Path)
    prep.add_argument('--exclusions',type=Path)
    prep.add_argument('--out',required=True,type=Path)
    train=subs.add_parser('train',help='Fit verifier or recognition baseline using train/validation only')
    train.add_argument('--mode',choices=['verifier','baseline'],default='verifier')
    train.add_argument('--data',required=True,type=Path)
    train.add_argument('--epochs',type=int,default=30)
    train.add_argument('--batch',type=int,default=256)
    train.add_argument('--lr',type=float,default=3e-4)
    train.add_argument('--seed',type=int,default=42)
    train.add_argument('--initialization',choices=['imagenet','random'],default='imagenet')
    train.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    train.add_argument('--out',required=True,type=Path)
    export=subs.add_parser('export-coreml',help='Export the recognition baseline for ChocoPada on iPad')
    export.add_argument('--baseline',required=True,type=Path,help='baseline.pt from train --mode baseline')
    export.add_argument('--out',required=True,type=Path,help='New directory for the model and labels')
    evaluation=subs.add_parser('evaluate',help='Evaluate immutable models on the fixed final set')
    evaluation.add_argument('--verifier',required=True,type=Path)
    evaluation.add_argument('--baseline',required=True,type=Path)
    evaluation.add_argument('--data',required=True,type=Path)
    evaluation.add_argument('--freeze',type=Path,default=Path('artifacts/evaluation-freeze.json'))
    evaluation.add_argument('--out',required=True,type=Path)
    benchmark=subs.add_parser('benchmark',help='Measure sequential HTTP verification latency')
    benchmark.add_argument('--url',required=True)
    benchmark.add_argument('--data',required=True,type=Path)
    benchmark.add_argument('--warmup',type=int,default=20)
    benchmark.add_argument('--count',type=int,default=1000)
    benchmark.add_argument('--runtime-report',type=Path,default=Path('reports/server-runtime.json'))
    benchmark.add_argument('--out',required=True,type=Path)
    return p


def main(argv=None):
    try:
        args=parser().parse_args(argv)
    except SystemExit as error:
        if error.code:print(json.dumps({'status':'error','message':'Invalid command arguments'}))
        raise
    from .data import DataError,QualityError
    try:
        if args.command=='prepare':
            from .data import prepare_dataset
            result=prepare_dataset(args.train_dir,args.test_dir,args.out,args.validation_fraction,
                                   args.seed,args.provenance,args.image_manifest,args.exclusions)
            summary={'dataset_id':result['dataset_id'],'supported_characters':len(result['supported_characters']),
                     'out':str(args.out),'writer_independence':result['writer_independence']}
        elif args.command=='train':
            from .training import train
            summary=train(args)
        elif args.command=='export-coreml':
            from .coreml import export_coreml
            summary=export_coreml(args.baseline,args.out)
        elif args.command=='evaluate':
            from .evaluation import evaluate
            summary=evaluate(args)
        else:
            from .evaluation import benchmark
            summary=benchmark(args)
        print(json.dumps({'status':'ok',**summary},ensure_ascii=False,allow_nan=False))
        return 0
    except QualityError as error:
        print(json.dumps({'status':'failed','message':str(error)},ensure_ascii=False))
        return 3
    except (ValueError,OSError,KeyError) as error:
        print(json.dumps({'status':'error','message':str(error)},ensure_ascii=False))
        return 1
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({'status':'error','message':str(error)},ensure_ascii=False))
        return 1


if __name__=='__main__':
    raise SystemExit(main())
