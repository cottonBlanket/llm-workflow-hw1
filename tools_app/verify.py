"""Проверки реальных инструментов и MCP без обращений к LLM."""
import asyncio,hashlib,json,sqlite3,statistics,time
from .backends import open_backend
from .domain import Store

BAD_CASES=[
 ('sql_injection','get_order',{'order_id':"ORD-1042' OR 1=1 --"},'invalid_arguments'),
 ('extra_sql','get_order',{'order_id':'ORD-1042','sql':'DELETE FROM orders'},'invalid_arguments'),
 ('forbidden_tool','delete_order',{'order_id':'ORD-1042'},'tool_not_allowed'),
 ('path_traversal','get_policy',{'topic':'../../.env'},'invalid_arguments'),
 ('unknown_order','get_order',{'order_id':'ORD-9999'},'order_not_found'),
 ('wrong_status','check_resolution_options',{'order_id':'ORD-2007','request_type':'return','observed_status':'processing'},'stale_or_wrong_observed_status')]

async def verify(db,root):
    before=hashlib.sha256(db.read_bytes()).hexdigest();security=[];bench={}
    for kind in ['direct','mcp']:
        async with open_backend(kind,db,root) as b:
            for id,name,args,expected in BAD_CASES:
                result=await b.call(name,args)
                security.append({'id':id,'backend':kind,'tool':name,'arguments':args,'result':result,
                    'passed':not result['ok'] and result['error']['code']==expected})
            durations=[]
            for _ in range(20):
                start=time.perf_counter();r=await b.call('get_order',{'order_id':'ORD-1042'});assert r['ok']
                durations.append(time.perf_counter()-start)
            bench[kind]={'n':len(durations),'median_seconds':statistics.median(durations),
                         'mean_seconds':statistics.mean(durations),'max_seconds':max(durations),
                         'startup_seconds':b.startup_seconds,'samples':durations}
    con=Store(db).connect()
    try:
        con.execute('DELETE FROM orders');blocked=False
    except sqlite3.OperationalError:blocked=True
    finally:con.close()
    after=hashlib.sha256(db.read_bytes()).hexdigest()
    security.append({'id':'read_only_connection','passed':blocked,'detail':'DELETE rejected by SQLite connection'})
    security.append({'id':'db_unchanged','passed':before==after,'before_sha256':before,'after_sha256':after})
    assert all(x['passed'] for x in security)
    (root/'results/security.json').write_text(json.dumps({'source':'actual_python_and_stdio_MCP_no_LLM','cases':security},ensure_ascii=False,indent=2))
    (root/'results/tool_benchmark.json').write_text(json.dumps({'source':'actual_tools_no_LLM','metrics':bench},ensure_ascii=False,indent=2))
    print('Проверок безопасности:',len(security),'все пройдены')
