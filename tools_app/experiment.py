import json,random,statistics,time,hashlib
from datetime import datetime,timezone
from .backends import open_backend

def evaluate(row,case):
    expected=case['expected_calls'];actual=[{'name':t['name'],'arguments':t['arguments']} for t in row['tool_trace']]
    precision=sum(call in expected for call in actual)/len(actual) if actual else 0
    recall=sum(call in actual for call in expected)/len(expected)
    out=row['output'];facts_ok=out is not None and all(out[k]==v for k,v in case['expected_facts'].items())
    return {'tool_precision':precision,'tool_recall':recall,'all_arguments_correct':bool(actual and precision==1),
        'task_success':bool(row['status']=='success' and facts_ok and recall==1 and all(t['result']['ok'] for t in row['tool_trace']))}

def summary(rows):
    result={}
    for backend in ['direct','mcp']:
        group=[r for r in rows if r['backend']==backend]
        if not group:continue
        result[backend]={'n':len(group),'task_success_rate':statistics.mean(r['evaluation']['task_success'] for r in group),
            'mean_tool_precision':statistics.mean(r['evaluation']['tool_precision'] for r in group),
            'mean_tool_recall':statistics.mean(r['evaluation']['tool_recall'] for r in group),
            'mean_tool_calls':statistics.mean(len(r['tool_trace']) for r in group),
            'mean_llm_calls':statistics.mean(len(r['llm_trace']) for r in group),
            'mean_seconds':statistics.mean(r['seconds'] for r in group),
            'mean_tool_seconds':statistics.mean(sum(t['seconds'] for t in r['tool_trace']) for r in group),
            'tool_errors':sum(not t['result']['ok'] for r in group for t in r['tool_trace']),
            'request_errors':sum(r['status']!='success' for r in group)}
    return result

async def compare(client,db,root,out,run_tools):
    if (out/'runs.json').exists():raise FileExistsError('Choose a new --out')
    out.mkdir(parents=True,exist_ok=True)
    cases=json.loads((root/'data/tool_cases.json').read_text());rows=[];rng=random.Random(42);startups=[]
    for case in cases:
        order=['direct','mcp'];rng.shuffle(order)
        for kind in order:
            async with open_backend(kind,db,root) as backend:
                startups.append({'id':case['id'],'backend':kind,'seconds':backend.startup_seconds})
                row=await run_tools(client,backend,case['query'])
            row.update(id=case['id'],query=case['query'],expected_calls=case['expected_calls'],expected_facts=case['expected_facts'])
            row['evaluation']=evaluate(row,case);rows.append(row)
            (out/'runs.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
            print(case['id'],kind,row['status'],'tools='+str(len(row['tool_trace'])),'LLM='+str(len(row['llm_trace'])),flush=True)
    meta={'source':'live_openrouter','model':client.model,'temperature':0,'max_tokens':4096,
          'interval':client.interval,'max_requests':client.max_requests,'http_requests':client.requests,
          'finished_at_utc':datetime.now(timezone.utc).isoformat(),'seed_order':42,
          'db_sha256':hashlib.sha256(db.read_bytes()).hexdigest(),'startup_measurements':startups,'metrics':summary(rows)}
    (out/'summary.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2));return rows,meta
