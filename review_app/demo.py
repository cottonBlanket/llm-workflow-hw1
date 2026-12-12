"""Управляемые ошибки для повторяемой демонстрации retry без сети."""
from copy import deepcopy
import json
from .client import Completion
from .generation import StructuredGenerator
from .models import ReviewAnalysis
from .workflow import run_workflow

GOOD_ANALYSIS = {'sentiment':'negative','issue':'delivery','needs_clarification':False,
                 'order_id':'ORD-1042','risk_level':'none','confidence':0.9,
                 'evidence':['опоздала на неделю'],'clarification_reason':None}
DEMO_REVIEW = 'Заказ ORD-1042: посылка опоздала на неделю.'
GOOD_PLAN = {'action':'investigate','reply':'Сожалеем о задержке. Для уточнения причин потребуется проверить доставку заказа.'}

class ScriptedClient:
    def __init__(self, outputs):
        self.outputs=iter(outputs)
        self.calls=[]
    def complete(self,messages,mode,schema):
        self.calls.append({'messages':deepcopy(messages),'mode':mode,'schema':schema})
        value=next(self.outputs)
        if isinstance(value,Exception): raise value
        return Completion(value if isinstance(value,str) else json.dumps(value,ensure_ascii=False),{})


def run_controlled_demos():
    bad={**GOOD_ANALYSIS,'confidence':1.4}
    corrected=run_workflow(StructuredGenerator(ScriptedClient([bad,GOOD_ANALYSIS,GOOD_PLAN])),DEMO_REVIEW)
    exhausted_client=ScriptedClient([bad,bad,bad])
    exhausted=run_workflow(StructuredGenerator(exhausted_client),DEMO_REVIEW)
    clean=run_workflow(StructuredGenerator(ScriptedClient([GOOD_ANALYSIS,GOOD_PLAN])),DEMO_REVIEW)
    malformed=StructuredGenerator(ScriptedClient(['```json\n{}\n```',GOOD_ANALYSIS])).generate(
        {'review':DEMO_REVIEW},ReviewAnalysis,'prompt_only',context={'review':DEMO_REVIEW})
    return {'source':'scripted_test_double_not_live_LLM', 'success':clean,
            'validation_repaired':corrected,'json_repaired':malformed.as_dict(),
            'retry_exhausted':exhausted,'exhausted_calls':len(exhausted_client.calls)}
