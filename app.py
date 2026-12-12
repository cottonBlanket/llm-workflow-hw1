"""CLI этапа 2: experiment, workflow, demo, schema."""
import argparse
import json
from pathlib import Path
from review_app.client import APIError, OpenRouterClient, load_key
from review_app.demo import run_controlled_demos
from review_app.experiments import run_experiment
from review_app.generation import StructuredGenerator
from review_app.models import ReviewAnalysis, ReplyPlan, FullReview
from review_app.workflow import run_workflow,run_one_shot

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['experiment','workflow','demo','schema'])
    parser.add_argument('--model',default='nvidia/nemotron-3.5-super-vl:free')
    parser.add_argument('--mode',choices=['prompt_only','json_schema','json_mode'],default='json_schema')
    parser.add_argument('--second-mode',choices=['json_schema','json_mode'],default='json_schema')
    parser.add_argument('--env-file',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--review',default='Заказ ORD-1042: посылка опоздала на неделю.')
    parser.add_argument('--architecture',choices=['sequential','one_shot'],default='sequential')
    parser.add_argument('--interval',type=float,default=4)
    parser.add_argument('--retries',type=int,choices=[0,1,2],default=2)
    parser.add_argument('--max-requests',type=int,default=45)
    args=parser.parse_args()
    if args.command=='schema':
        target=args.out or ROOT/'schemas';target.mkdir(parents=True,exist_ok=True)
        for model in [ReviewAnalysis,ReplyPlan,FullReview]:
            (target/(model.__name__+'.json')).write_text(json.dumps(model.model_json_schema(),ensure_ascii=False,indent=2))
        print('Schemas:',target);return
    if args.command=='demo':
        value=run_controlled_demos()
    else:
        try:key=load_key(args.env_file)
        except APIError as exc:parser.error(exc.detail)
        client=OpenRouterClient(args.model,key,interval=args.interval,max_requests=args.max_requests)
        if args.command=='experiment':
            cases=json.loads((ROOT/'data/test_cases.json').read_text())
            run_experiment(client,cases,args.out or ROOT/'results/live',second_mode=args.second_mode,max_retries=args.retries)
            return
        execute=run_workflow if args.architecture=='sequential' else run_one_shot
        value=execute(StructuredGenerator(client,args.retries),args.review,args.mode)
    if args.out:
        if args.out.exists():raise FileExistsError('Choose a new --out')
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    print(json.dumps(value,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
