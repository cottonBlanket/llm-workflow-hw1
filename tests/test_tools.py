import asyncio,json,sqlite3,tempfile,unittest,hashlib
from pathlib import Path
from pydantic import ValidationError
from tools_app.domain import Store,init_db,tool_definitions
from tools_app.backends import open_backend
from tools_app.runner import run_tools,ToolAnswer
from review_app.client import APIError,Completion
from review_app.generation import StructuredGenerator
from review_app.models import ReviewAnalysis
ROOT=Path(__file__).resolve().parents[1]

def tool_reply(name,args,id='call1'):
    return {'message':{'role':'assistant','content':None,'tool_calls':[{'id':id,'type':'function','function':{'name':name,'arguments':json.dumps(args)}}]},'finish_reason':'tool_calls','usage':{}}
def final_reply(data):return {'message':{'role':'assistant','content':json.dumps(data,ensure_ascii=False)},'finish_reason':'stop','usage':{}}
ANSWER={'action':'thank','reply':'Заказ передан в доставку.','order_statuses':{'ORD-1042':'shipped'},'policy_codes':[],'allowed_options':[],'sources':['get_order']}
class FakeLLM:
    def __init__(self,replies):self.replies=iter(replies);self.messages=[]
    def chat(self,messages,tools):
        from copy import deepcopy
        self.messages.append(deepcopy(messages));reply=next(self.replies)
        if isinstance(reply,Exception):raise reply
        return reply

class DomainTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.db=Path(self.tmp.name)/'store.sqlite3'
        init_db(self.db,ROOT/'data/store_fixture.json');self.store=Store(self.db)
    def tearDown(self):self.tmp.cleanup()
    def test_order(self):self.assertEqual(self.store.dispatch('get_order',{'order_id':'ORD-1042'})['data']['status'],'shipped')
    def test_sql_injection(self):self.assertEqual(self.store.dispatch('get_order',{'order_id':"ORD-1042' OR 1=1 --"})['error']['code'],'invalid_arguments')
    def test_extra_sql(self):self.assertFalse(self.store.dispatch('get_order',{'order_id':'ORD-1042','sql':'DELETE FROM orders'})['ok'])
    def test_unknown_function(self):self.assertEqual(self.store.dispatch('delete_order',{})['error']['code'],'tool_not_allowed')
    def test_unknown_order(self):self.assertEqual(self.store.dispatch('get_order',{'order_id':'ORD-9999'})['error']['code'],'order_not_found')
    def test_path_traversal(self):self.assertFalse(self.store.dispatch('get_policy',{'topic':'../../.env'})['ok'])
    def test_wrong_status(self):self.assertEqual(self.store.dispatch('check_resolution_options',{'order_id':'ORD-2007','request_type':'return','observed_status':'processing'})['error']['code'],'stale_or_wrong_observed_status')
    def test_eligible_return(self):self.assertEqual(self.store.check_resolution_options('ORD-2007','return','delivered')['allowed_options'],['return_request'])
    def test_expired_return(self):self.assertFalse(self.store.check_resolution_options('ORD-4014','return','delivered')['eligible'])
    def test_cancel_processing_only(self):
        self.assertTrue(self.store.check_resolution_options('ORD-3099','cancel','processing')['eligible'])
        self.assertFalse(self.store.check_resolution_options('ORD-1042','cancel','shipped')['eligible'])
    def test_readonly_connection(self):
        con=self.store.connect()
        try:
            with self.assertRaises(sqlite3.OperationalError):con.execute('DELETE FROM orders')
        finally:con.close()
    def test_db_not_mutated(self):
        before=hashlib.sha256(self.db.read_bytes()).digest()
        self.store.dispatch('check_resolution_options',{'order_id':'ORD-2007','request_type':'return','observed_status':'delivered'})
        self.assertEqual(before,hashlib.sha256(self.db.read_bytes()).digest())
    def test_init_refuses_overwrite(self):
        with self.assertRaises(FileExistsError):init_db(self.db,ROOT/'data/store_fixture.json')
    def test_grounding_validator(self):
        with self.assertRaises(ValidationError):ToolAnswer.model_validate(ANSWER,context={'facts':{'statuses':{},'sources':set(),'options':set(),'policies':set()}})

class MCPAndLoopTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.db=Path(self.tmp.name)/'store.sqlite3';init_db(self.db,ROOT/'data/store_fixture.json')
    async def asyncTearDown(self):self.tmp.cleanup()
    async def test_real_mcp_discovery_and_parity(self):
        async with open_backend('mcp',self.db,ROOT) as mcp:
            self.assertEqual(await mcp.list_tools(),tool_definitions())
            for name,args in [('get_order',{'order_id':'ORD-1042'}),('get_policy',{'topic':'return'}),('check_resolution_options',{'order_id':'ORD-2007','request_type':'return','observed_status':'delivered'})]:
                self.assertEqual(await mcp.call(name,args),Store(self.db).dispatch(name,args))
    async def test_real_mcp_errors(self):
        async with open_backend('mcp',self.db,ROOT) as mcp:
            for name,args in [('get_order',{'order_id':"x' OR 1=1"}),('delete_order',{}),('get_order',{'order_id':'ORD-1042','sql':'DELETE'})]:
                self.assertFalse((await mcp.call(name,args))['ok'])
    async def test_loop_passes_tool_id_and_result(self):
        client=FakeLLM([tool_reply('get_order',{'order_id':'ORD-1042'}),final_reply(ANSWER)])
        async with open_backend('direct',self.db,ROOT) as b:result=await run_tools(client,b,'status')
        self.assertEqual(result['status'],'success')
        self.assertEqual(client.messages[1][-1]['tool_call_id'],'call1')
        self.assertIn('shipped',client.messages[1][-1]['content'])
    async def test_multi_round_prerequisite(self):
        output={**ANSWER,'order_statuses':{'ORD-2007':'delivered'},'allowed_options':['return_request'],'policy_codes':['RETURN-14'],'sources':['get_order','check_resolution_options']}
        client=FakeLLM([tool_reply('get_order',{'order_id':'ORD-2007'}),tool_reply('check_resolution_options',{'order_id':'ORD-2007','request_type':'return','observed_status':'delivered'},'call2'),final_reply(output)])
        async with open_backend('mcp',self.db,ROOT) as b:r=await run_tools(client,b,'return')
        self.assertEqual(r['status'],'success');self.assertEqual(len(r['tool_trace']),2)
    async def test_checker_requires_get_order(self):
        client=FakeLLM([tool_reply('check_resolution_options',{'order_id':'ORD-2007','request_type':'return','observed_status':'delivered'})])
        async with open_backend('direct',self.db,ROOT) as b:r=await run_tools(client,b,'return',max_rounds=1)
        self.assertEqual(r['tool_trace'][0]['result']['error']['code'],'get_order_required_first')
    async def test_limit_stops_repeated_tools(self):
        client=FakeLLM([tool_reply('get_order',{'order_id':'ORD-1042'})]*4)
        async with open_backend('direct',self.db,ROOT) as b:r=await run_tools(client,b,'q',max_tool_calls=2)
        self.assertEqual(r['status'],'tool_call_limit');self.assertEqual(len(r['tool_trace']),2)
    async def test_bad_arguments_json(self):
        reply=tool_reply('get_order',{});reply['message']['tool_calls'][0]['function']['arguments']='not JSON'
        async with open_backend('direct',self.db,ROOT) as b:r=await run_tools(FakeLLM([reply]),b,'q',max_rounds=1)
        self.assertEqual(r['tool_trace'][0]['result']['error']['code'],'invalid_arguments_json')
    async def test_unknown_tool_in_loop(self):
        async with open_backend('direct',self.db,ROOT) as b:r=await run_tools(FakeLLM([tool_reply('delete_order',{})]),b,'q',max_rounds=1)
        self.assertEqual(r['tool_trace'][0]['result']['error']['code'],'tool_not_allowed')
    async def test_final_validation_retry(self):
        bad={**ANSWER,'order_statuses':{'ORD-1042':'delivered'}}
        client=FakeLLM([tool_reply('get_order',{'order_id':'ORD-1042'}),final_reply(bad),final_reply(ANSWER)])
        async with open_backend('direct',self.db,ROOT) as b:r=await run_tools(client,b,'q')
        self.assertEqual(r['status'],'success');self.assertEqual(r['final_validation_retries'],1)
    async def test_transport_failure(self):
        async with open_backend('direct',self.db,ROOT) as b:r=await run_tools(FakeLLM([APIError('http_429')]),b,'q')
        self.assertEqual(r['status'],'transport_error')
    async def test_stage2_analysis_integrated(self):
        from review_app.demo import ScriptedClient,GOOD_ANALYSIS,DEMO_REVIEW
        analysis=StructuredGenerator(ScriptedClient([GOOD_ANALYSIS])).generate({'review':DEMO_REVIEW},ReviewAnalysis,'json_schema',context={'review':DEMO_REVIEW})
        client=FakeLLM([tool_reply('get_order',{'order_id':'ORD-1042'}),final_reply({**ANSWER,'action':'investigate'})])
        async with open_backend('mcp',self.db,ROOT) as b:r=await run_tools(client,b,DEMO_REVIEW,analysis=analysis.value)
        self.assertEqual(r['status'],'success');self.assertIn('validated_analysis',client.messages[0][1]['content'])

if __name__=='__main__':unittest.main()
