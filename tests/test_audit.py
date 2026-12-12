import json,unittest,tempfile
from pathlib import Path
from pydantic import ValidationError
from review_app.client import APIError
from tools_app.llm import validate_message,ToolClient
from unittest.mock import patch
from tools_app.domain import init_db
from tools_app.demo import demonstration
from tools_app.runner import run_tools
from tools_app.backends import open_backend
ROOT=Path(__file__).resolve().parents[1]
class ProtocolTests(unittest.TestCase):
 def test_malformed_choice_is_api_error(self):
  class Response:
   def __enter__(self):return self
   def __exit__(self,*args):pass
   def read(self):return b'{"choices":[null]}'
  client=ToolClient('test/model','placeholder-not-a-real-key')
  with patch('urllib.request.urlopen',return_value=Response()):
   with self.assertRaises(APIError) as ctx:client.chat([],[])
  self.assertEqual(ctx.exception.code,'invalid_envelope')
 def test_valid_tool_call(self):
  validate_message({'role':'assistant','content':None,'tool_calls':[{'id':'x','type':'function','function':{'name':'get_order','arguments':'{}'}}]})
 def test_missing_id(self):
  with self.assertRaises(APIError):validate_message({'role':'assistant','tool_calls':[{'type':'function','function':{'name':'get_order','arguments':'{}'}}]})
 def test_duplicate_ids(self):
  call={'id':'x','type':'function','function':{'name':'get_order','arguments':'{}'}}
  with self.assertRaises(APIError):validate_message({'role':'assistant','tool_calls':[call,call]})
 def test_wrong_calls_type(self):
  with self.assertRaises(APIError):validate_message({'role':'assistant','tool_calls':'bad'})
 def test_non_object_message(self):
  with self.assertRaises(APIError):validate_message(None)
 def test_empty_content(self):
  with self.assertRaises(APIError):validate_message({'role':'assistant','content':None})
class AuditIntegration(unittest.IsolatedAsyncioTestCase):
 async def asyncSetUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.db=Path(self.tmp.name)/'store.sqlite3'
  init_db(self.db,ROOT/'data/store_fixture.json')
 async def asyncTearDown(self):self.tmp.cleanup()
 async def test_complete_demo_real_mcp(self):
  result=await demonstration('mcp',self.db,ROOT)
  self.assertEqual(result['analysis_stage']['status'],'success')
  self.assertEqual(result['tools_stage']['status'],'success')
  self.assertEqual(result['tools_stage']['output']['allowed_options'],['return_request'])
  self.assertEqual(len(result['tools_stage']['tool_trace']),2)
 async def test_corrupt_message_is_controlled_failure(self):
  class Broken:
   def chat(self,*args):return {'message':None,'finish_reason':'stop'}
  async with open_backend('direct',self.db,ROOT) as b:result=await run_tools(Broken(),b,'status')
  self.assertEqual(result['status'],'transport_error')
 async def test_input_limit(self):
  async with open_backend('direct',self.db,ROOT) as b:
   with self.assertRaises(ValueError):await run_tools(None,b,'x'*20001)
 async def test_discovery_failure(self):
  class Broken:
   name='broken'
   async def list_tools(self):raise RuntimeError('gone')
  r=await run_tools(None,Broken(),'status')
  self.assertEqual(r['status'],'tool_discovery_error')
