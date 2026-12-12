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
            validate_message(choice.get('message'))
            return {'message':choice['message'],'finish_reason':choice.get('finish_reason'),
                    'usage':data.get('usage',{}),'generation_id':data.get('id'),'model':data.get('model')}
        except urllib.error.HTTPError as exc:
            try:detail=str(json.loads(exc.read(16000)).get('error',{}))
            except ValueError:detail='No JSON error'
            raise APIError(f'http_{exc.code}',detail.replace(self._key,'[REDACTED]')[:1500]) from exc
        except (urllib.error.URLError,TimeoutError,OSError) as exc:raise APIError('network_error') from exc
        except (KeyError,IndexError,TypeError,ValueError,AttributeError) as exc:raise APIError('invalid_envelope') from exc
        finally:self._finished_at=time.monotonic()


def validate_message(message):
    """Проверка протокольной структуры, отдельно от JSON-аргументов инструмента."""
    if not isinstance(message,dict) or message.get('role')!='assistant':
        raise APIError('invalid_message')
    calls=message.get('tool_calls')
    if calls is not None and not isinstance(calls,list):raise APIError('invalid_tool_calls')
    ids=set()
    for call in calls or []:
        if not isinstance(call,dict):raise APIError('invalid_tool_calls')
        id=call.get('id');function=call.get('function')
        if not isinstance(id,str) or not id or id in ids or call.get('type')!='function':
            raise APIError('invalid_tool_calls')
        ids.add(id)
        if not isinstance(function,dict) or not isinstance(function.get('name'),str) or not function['name'] or not isinstance(function.get('arguments'),str):
            raise APIError('invalid_tool_calls')
    if not calls and not isinstance(message.get('content'),str):raise APIError('empty_model_content')
