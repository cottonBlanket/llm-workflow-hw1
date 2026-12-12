from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import urllib.error
from pydantic import ValidationError
from review_app.client import APIError,Completion,OpenRouterClient
from review_app.demo import DEMO_REVIEW,GOOD_ANALYSIS,GOOD_PLAN,ScriptedClient,run_controlled_demos
from review_app.experiments import summarise,sum_known
from review_app.generation import StructuredGenerator,parse_json
from review_app.models import FullReview,ReviewAnalysis,ReplyPlan
from review_app.workflow import run_one_shot,run_workflow

ROOT=Path(__file__).resolve().parents[1]

class Contracts(unittest.TestCase):
    def test_valid(self):
        x=ReviewAnalysis.model_validate(GOOD_ANALYSIS,context={'review':DEMO_REVIEW})
        self.assertEqual(x.order_id,'ORD-1042')
    def test_bad_fixtures(self):
        for case in json.loads((ROOT/'data/invalid_outputs.json').read_text()):
            with self.subTest(case=case['id']):
                with self.assertRaises(ValidationError):
                    ReviewAnalysis.model_validate(case['output'],context={'review':case['review']})
    def test_missing_nullable_is_not_default(self):
        bad=deepcopy(GOOD_ANALYSIS);del bad['order_id']
        with self.assertRaises(ValidationError):ReviewAnalysis.model_validate(bad)
    def test_null_allowed(self):
        value={**GOOD_ANALYSIS,'order_id':None}
        self.assertIsNone(ReviewAnalysis.model_validate(value).order_id)
    def test_blank_reason(self):
        with self.assertRaises(ValidationError):
            ReviewAnalysis.model_validate({**GOOD_ANALYSIS,'needs_clarification':True,'clarification_reason':'   '})
    def test_empty_input(self):
        with self.assertRaises(ValidationError):
            ReviewAnalysis.model_validate(GOOD_ANALYSIS,context={'review':''})
    def test_high_risk_requires_escalation(self):
        a=ReviewAnalysis.model_validate({**GOOD_ANALYSIS,'risk_level':'high'})
        with self.assertRaises(ValidationError):ReplyPlan.model_validate(GOOD_PLAN,context={'analysis':a})
    def test_blank_reply(self):
        with self.assertRaises(ValidationError):ReplyPlan.model_validate({'action':'thank','reply':' '})
    def test_schema_contract(self):
        s=ReviewAnalysis.model_json_schema()
        self.assertFalse(s['additionalProperties'])
        self.assertEqual(set(s['required']),set(s['properties']))
        self.assertGreaterEqual(len(s['properties']),5)
        self.assertEqual(s['properties']['confidence']['maximum'],1)
    def test_semantically_wrong_can_pass(self):
        # Согласованный типами ложный вывод: Pydantic не понимает смысл жалобы.
        wrong={**GOOD_ANALYSIS,'sentiment':'positive','issue':'none'}
        self.assertEqual(ReviewAnalysis.model_validate(wrong,context={'review':DEMO_REVIEW}).sentiment,'positive')

class GenerationTests(unittest.TestCase):
    def test_retry_uses_feedback(self):
        c=ScriptedClient([{**GOOD_ANALYSIS,'confidence':2},GOOD_ANALYSIS])
        g=StructuredGenerator(c).generate({'review':DEMO_REVIEW},ReviewAnalysis,'prompt_only',context={'review':DEMO_REVIEW})
        self.assertEqual(g.status,'success');self.assertEqual(len(g.attempts),2)
        self.assertIn('confidence',c.calls[1]['messages'][-1]['content'])
        self.assertEqual(c.calls[1]['messages'][-2]['role'],'assistant')
    def test_json_retry(self):
        c=ScriptedClient(['bad',GOOD_ANALYSIS])
        g=StructuredGenerator(c).generate({},ReviewAnalysis,'json_schema')
        self.assertFalse(g.attempts[0]['json_valid']);self.assertEqual(g.status,'success')
    def test_exhaustion_stops_workflow(self):
        c=ScriptedClient([{}, {}, {}])
        result=run_workflow(StructuredGenerator(c),DEMO_REVIEW)
        self.assertEqual(result['status'],'analysis_failed');self.assertNotIn('plan',result['stages'])
        self.assertEqual(len(c.calls),3)
    def test_transfer_validated_data(self):
        c=ScriptedClient([GOOD_ANALYSIS,GOOD_PLAN])
        result=run_workflow(StructuredGenerator(c),DEMO_REVIEW)
        payload=json.loads(c.calls[1]['messages'][1]['content'])
        self.assertEqual(payload['analysis'],GOOD_ANALYSIS)
        self.assertEqual(result['output']['action'],'investigate')
    def test_plan_fail_no_partial_success(self):
        c=ScriptedClient([GOOD_ANALYSIS,{}, {}, {}])
        result=run_workflow(StructuredGenerator(c),DEMO_REVIEW)
        self.assertEqual(result['status'],'plan_failed');self.assertIsNone(result['output'])
    def test_transport_not_validation_retry(self):
        c=ScriptedClient([APIError('http_429','upstream')])
        result=StructuredGenerator(c).generate({},ReviewAnalysis,'json_schema')
        self.assertEqual(result.status,'transport_error');self.assertEqual(len(c.calls),1)
    def test_maximum_retries(self):
        with self.assertRaises(ValueError):StructuredGenerator(ScriptedClient([]),3)
    def test_truncation_not_accepted(self):
        class Truncated:
            def complete(self,*a):return Completion(json.dumps(GOOD_ANALYSIS),{},'length')
        r=StructuredGenerator(Truncated(),0).generate({},ReviewAnalysis,'prompt_only')
        self.assertEqual(r.status,'validation_exhausted')
    def test_one_shot_preserved(self):
        c=ScriptedClient([{**GOOD_ANALYSIS,**GOOD_PLAN}])
        self.assertEqual(run_one_shot(StructuredGenerator(c),DEMO_REVIEW)['status'],'success')
        self.assertEqual(len(c.calls),1)
    def test_controlled_demos(self):
        result=run_controlled_demos()
        self.assertEqual(result['validation_repaired']['status'],'success')
        self.assertEqual(result['exhausted_calls'],3)
    def test_length_limit(self):
        with self.assertRaises(ValueError):run_workflow(StructuredGenerator(ScriptedClient([])),'x'*20001)

class TransportAndMetrics(unittest.TestCase):
    def test_parse_nonfinite_and_duplicates(self):
        for raw in ['{"x":NaN}','{"x":1,"x":2}','```json\n{}\n```']:
            with self.assertRaises(ValueError):parse_json(raw)
    def test_missing_usage_is_unknown(self):
        self.assertIsNone(sum_known([{'usage':{}}],'total_tokens'))
    def test_token_total(self):
        self.assertEqual(sum_known([{'usage':{'total_tokens':5}},{'usage':{'total_tokens':7}}],'total_tokens'),12)
    def test_modes_really_change_transport(self):
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return json.dumps({'choices':[{'message':{'content':'{}'}}]}).encode()
        client=OpenRouterClient('test/model','test-not-a-real-key',interval=0)
        with patch('urllib.request.urlopen',return_value=Response()) as urlopen:
            client.complete([],'prompt_only',{'type':'object'})
            self.assertNotIn('response_format',json.loads(urlopen.call_args.args[0].data))
            client.complete([],'json_schema',{'type':'object'})
            body=json.loads(urlopen.call_args.args[0].data)
            self.assertEqual(body['response_format']['type'],'json_schema')
            self.assertTrue(body['response_format']['json_schema']['strict'])
            self.assertTrue(body['provider']['require_parameters'])
    def test_non_json_envelope(self):
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return b'not-json'
        c=OpenRouterClient('test/model','test-not-a-real-key')
        with patch('urllib.request.urlopen',return_value=Response()):
            with self.assertRaises(APIError) as ctx:c.complete([],'prompt_only',{})
        self.assertEqual(ctx.exception.code,'invalid_envelope')
    def test_non_object_envelope(self):
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return b'[]'
        c=OpenRouterClient('test/model','test-not-a-real-key')
        with patch('urllib.request.urlopen',return_value=Response()):
            with self.assertRaises(APIError) as ctx:c.complete([],'prompt_only',{})
        self.assertEqual(ctx.exception.code,'invalid_envelope')
    def test_request_budget(self):
        c=OpenRouterClient('test/model','test-not-a-real-key',max_requests=1);c.requests=1
        with self.assertRaises(APIError):c.complete([],'prompt_only',{})
    def test_cases(self):
        rows=json.loads((ROOT/'data/test_cases.json').read_text())
        self.assertGreaterEqual(len(rows),10)
        self.assertEqual(len(set(x['id'] for x in rows)),len(rows))
    def test_http_redacts_key(self):
        import io
        c=OpenRouterClient('test/model','secret-test-key')
        error=urllib.error.HTTPError('url',400,'error',{},io.BytesIO(b'{"error":{"message":"secret-test-key"}}'))
        with patch('urllib.request.urlopen',side_effect=error):
            with self.assertRaises(APIError) as ctx:c.complete([],'json_schema',{})
        self.assertNotIn('secret-test-key',ctx.exception.detail)

if __name__=='__main__':unittest.main()
