"""Воспроизводимая демонстрация без LLM API; инструменты и MCP настоящие."""
import json
from review_app.client import Completion
from review_app.generation import StructuredGenerator
from review_app.models import ReviewAnalysis
from .backends import open_backend
from .runner import run_tools

REVIEW='Заказ ORD-2007: хочу узнать, допустима ли заявка на возврат.'

class DemoClient:
    def __init__(self):self.round=0
    def complete(self,messages,mode,schema):
        value={'sentiment':'neutral','issue':'other','needs_clarification':False,
               'order_id':'ORD-2007','risk_level':'none','confidence':0.9,
               'evidence':['заявка на возврат'],'clarification_reason':None}
        return Completion(json.dumps(value,ensure_ascii=False),{})
    def chat(self,messages,tools):
        self.round+=1
        if self.round==1:
            name,args='get_order',{'order_id':'ORD-2007'}
        elif self.round==2:
            order=json.loads(messages[-1]['content'])['data']
            name,args='check_resolution_options',{'order_id':order['order_id'],'request_type':'return','observed_status':order['status']}
        else:
            results=[json.loads(m['content'])['data'] for m in messages if m['role']=='tool']
            order,check=results
            answer={'action':'investigate','reply':'Заявка на возврат допустима по учебным правилам. Никаких действий над заказом не выполнено.',
                    'order_statuses':{order['order_id']:order['status']},'policy_codes':[check['policy_code']],
                    'allowed_options':check['allowed_options'],'sources':['get_order','check_resolution_options']}
            return {'message':{'role':'assistant','content':json.dumps(answer,ensure_ascii=False)},'finish_reason':'stop','usage':{}}
        return {'message':{'role':'assistant','content':None,'tool_calls':[{'id':'demo-'+str(self.round),'type':'function',
                'function':{'name':name,'arguments':json.dumps(args)}}]},'finish_reason':'tool_calls','usage':{}}

async def demonstration(kind,db,root):
    client=DemoClient()
    analysis=StructuredGenerator(client).generate({'review':REVIEW},ReviewAnalysis,'json_schema',context={'review':REVIEW})
    async with open_backend(kind,db,root) as backend:
        result=await run_tools(client,backend,REVIEW,analysis=analysis.value)
    return {'source':'controlled_LLM_replies_actual_tools_not_live_LLM','review':REVIEW,
            'analysis_stage':analysis.as_dict(),'tools_stage':result}
