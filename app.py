"""ДЗ3: инструменты, MCP-клиент, Tool Calling и интеграция с ДЗ2."""
import argparse,asyncio,json
from pathlib import Path
from review_app.client import load_key,APIError
from review_app.generation import StructuredGenerator
from review_app.models import ReviewAnalysis
from tools_app.domain import init_db
from tools_app.backends import open_backend
from tools_app.llm import ToolClient
from tools_app.runner import run_tools
from tools_app.experiment import compare
ROOT=Path(__file__).resolve().parent

async def execute(args):
    db=args.db or ROOT/'data/store.sqlite3'
    if args.out and args.command!='experiment' and args.out.exists():
        raise FileExistsError('Choose a new --out')
    if args.command=='init-db':init_db(db,ROOT/'data/store_fixture.json');print('Учебная БД создана');return
    if not db.exists():raise FileNotFoundError('Сначала python app.py init-db')
    if args.command=='demo':
        from tools_app.demo import demonstration
        result=await demonstration(args.backend,db,ROOT)
        save(result,args.out);return
    if args.command=='verify':
        from tools_app.verify import verify
        await verify(db,ROOT);return
    if args.command in ['list-tools','call-tool']:
        async with open_backend(args.backend,db,ROOT) as backend:
            result=await backend.list_tools() if args.command=='list-tools' else await backend.call(args.name,json.loads(args.arguments))
    else:
        client=ToolClient(args.model,load_key(args.env_file),interval=4,max_requests=args.max_requests)
        if args.command=='experiment':
            await compare(client,db,ROOT,args.out or ROOT/'results/live',run_tools);return
        analysis=None
        if args.command=='pipeline':
            generation=StructuredGenerator(client).generate({'review':args.query},ReviewAnalysis,'json_schema',context={'review':args.query})
            if generation.value is None:
                return save({'status':'analysis_failed','analysis_stage':generation.as_dict()},args.out)
            analysis=generation.value
        async with open_backend(args.backend,db,ROOT) as backend:
            result=await run_tools(client,backend,args.query,analysis=analysis)
        if args.command=='pipeline':result['analysis_stage']=generation.as_dict()
    save(result,args.out)

def save(result,out):
    if out:
        if out.exists():raise FileExistsError('Choose a new --out')
        out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['init-db','list-tools','call-tool','query','pipeline','experiment','verify','demo'])
    p.add_argument('--backend',choices=['direct','mcp'],default='direct')
    p.add_argument('--db',type=Path);p.add_argument('--env-file',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--model',default='nvidia/nemotron-3.5-super-vl:free')
    p.add_argument('--max-requests',type=int,default=23)
    p.add_argument('--query',default='Какой статус заказа ORD-1042?')
    p.add_argument('--name',default='get_order');p.add_argument('--arguments',default='{"order_id":"ORD-1042"}')
    args=p.parse_args()
    try:asyncio.run(execute(args))
    except (APIError,ValueError,FileNotFoundError,FileExistsError) as exc:
        print(json.dumps({'status':'configuration_error','error':exc.code if isinstance(exc,APIError) else str(exc)},ensure_ascii=False))
        raise SystemExit(2)
if __name__=='__main__':main()
