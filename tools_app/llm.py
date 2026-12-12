"""OpenRouter Chat Completions с нативными tool_calls."""
import json,time,urllib.request,urllib.error
from review_app.client import OpenRouterClient,APIError

class ToolClient(OpenRouterClient):
    def chat(self,messages,tools):
        if self.requests>=self.max_requests:raise APIError('request_budget_exhausted')
        if self._finished_at is not None:time.sleep(max(0,self.interval-(time.monotonic()-self._finished_at)))
        self.requests+=1
        body={'model':self.model,'messages':messages,'tools':tools,'tool_choice':'auto',
              'temperature':0,'max_tokens':4096,'provider':{'require_parameters':True}}
        request=urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',json.dumps(body,ensure_ascii=False).encode(),
            {'Authorization':'Bearer '+self._key,'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(request,timeout=self.timeout) as response:data=json.load(response)
            if not isinstance(data,dict) or 'choices' not in data:raise APIError('invalid_envelope')
            choice=data['choices'][0]
            return {'message':choice['message'],'finish_reason':choice.get('finish_reason'),
                    'usage':data.get('usage',{}),'generation_id':data.get('id'),'model':data.get('model')}
        except urllib.error.HTTPError as exc:
            try:detail=str(json.loads(exc.read(16000)).get('error',{}))
            except ValueError:detail='No JSON error'
            raise APIError(f'http_{exc.code}',detail.replace(self._key,'[REDACTED]')[:1500]) from exc
        except (urllib.error.URLError,TimeoutError,OSError) as exc:raise APIError('network_error') from exc
        except (KeyError,IndexError,TypeError,ValueError) as exc:raise APIError('invalid_envelope') from exc
        finally:self._finished_at=time.monotonic()
