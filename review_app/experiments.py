"""Парное сравнение режимов структурированного анализа."""
from __future__ import annotations
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import statistics
from .generation import StructuredGenerator
from .models import ReviewAnalysis


def sum_known(attempts,field):
    vals=[a.get('usage',{}).get(field) for a in attempts]
    return sum(vals) if vals and all(type(v) in (int,float) for v in vals) else None


def summarise(rows):
    output={}
    for mode in dict.fromkeys(r['mode'] for r in rows):
        group=[r for r in rows if r['mode']==mode]
        answered=[r for r in group if r['attempts'][0]['raw'] is not None]
        successful=[r for r in group if r['status']=='success']
        def mean_or_none(values):
            return statistics.mean(values) if values and all(v is not None for v in values) else None
        output[mode]={'n':len(group),
            'first_json_rate_all':sum(r['attempts'][0]['json_valid'] is True for r in group)/len(group),
            'first_pydantic_rate_all':sum(r['attempts'][0]['pydantic_valid'] for r in group)/len(group),
            'first_json_rate_answered':sum(r['attempts'][0]['json_valid'] is True for r in answered)/len(answered) if answered else None,
            'first_pydantic_rate_answered':sum(r['attempts'][0]['pydantic_valid'] for r in answered)/len(answered) if answered else None,
            'final_success_rate':len(successful)/len(group),
            'mean_validation_retries':statistics.mean(r['validation_retries'] for r in group),
            'mean_seconds':statistics.mean(r['seconds'] for r in group),
            'mean_tokens_all':mean_or_none([r['total_tokens'] for r in group]),
            'tokens_coverage':sum(r['total_tokens'] is not None for r in group)/len(group),
            'mean_tokens_successful':mean_or_none([r['total_tokens'] for r in successful]),
            'mean_cost_usd_all':mean_or_none([r['cost_usd'] for r in group]),
            'mean_quality_all':statistics.mean(r['quality'] for r in group),
            'transport_errors':sum(r['status']=='transport_error' for r in group),
            'validation_exhausted':sum(r['status']=='validation_exhausted' for r in group)}
    return output


def run_experiment(client, cases, out:Path, *, second_mode='json_schema',max_retries=2):
    if second_mode not in ('json_schema','json_mode'):raise ValueError('invalid second_mode')
    if (out/'runs.json').exists():raise FileExistsError('Choose a new --out; existing results are immutable')
    out.mkdir(parents=True,exist_ok=True)
    generator=StructuredGenerator(client,max_retries)
    rows=[]
    rng=random.Random(42)
    for case in cases:
        modes=['prompt_only',second_mode];rng.shuffle(modes)
        for mode in modes:
            result=generator.generate({'review':case['text']},ReviewAnalysis,mode,context={'review':case['text']})
            row={**result.as_dict(),'id':case['id'],'mode':mode,'review':case['text'],'expected':case['expected']}
            value=row['output']
            row['quality']=sum(value[k]==v for k,v in case['expected'].items())/len(case['expected']) if value else 0
            row['total_tokens']=sum_known(row['attempts'],'total_tokens')
            row['cost_usd']=sum_known(row['attempts'],'cost')
            rows.append(row)
            (out/'runs.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
            print(case['id'],mode,row['status'],'attempts='+str(len(row['attempts'])),flush=True)
    meta={'source':'live_openrouter','model_requested':client.model,'temperature':0,
          'max_tokens':client.max_tokens,'interval_after_response':client.interval,
          'max_validation_retries':max_retries,'seed_order':42,'second_mode':second_mode,
          'python':platform.python_version(),'pydantic':importlib.metadata.version('pydantic'),
          'finished_at_utc':datetime.now(timezone.utc).isoformat(),'http_requests':client.requests,
          'metrics':summarise(rows)}
    (out/'summary.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    return rows,meta
