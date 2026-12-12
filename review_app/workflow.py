"""Продолжение Sequential и One-shot из ДЗ1 с валидируемыми контрактами."""
from .generation import StructuredGenerator
from .models import ReviewAnalysis, ReplyPlan, FullReview


def run_workflow(generator: StructuredGenerator, review: str, mode: str = 'json_schema') -> dict:
    _check_input(review)
    analysis = generator.generate({'review': review}, ReviewAnalysis, mode, context={'review':review})
    stages = {'analysis': analysis.as_dict()}
    if analysis.value is None:
        return {'status':'analysis_failed', 'output':None, 'stages':stages}
    # Данные передаются дальше ТОЛЬКО после успешной Pydantic-валидации.
    plan = generator.generate({'review':review,'analysis':analysis.value.model_dump()}, ReplyPlan, mode,
        task='По проверенному анализу выбери действие и составь ответ клиенту',
        context={'analysis':analysis.value})
    stages['plan'] = plan.as_dict()
    if plan.value is None:
        return {'status':'plan_failed','output':None,'stages':stages}
    output = FullReview.model_validate({**analysis.value.model_dump(),**plan.value.model_dump()},
                                      context={'review':review})
    return {'status':'success','output':output.model_dump(),'stages':stages}


def run_one_shot(generator: StructuredGenerator, review: str, mode: str = 'json_schema') -> dict:
    _check_input(review)
    result=generator.generate({'review':review}, FullReview, mode,
        task='Одновременно проанализируй отзыв и подготовь действие и ответ',context={'review':review})
    return {'status':result.status,'output':result.value.model_dump() if result.value else None,
            'stages':{'one_shot':result.as_dict()}}


def _check_input(review):
    if not isinstance(review,str) or len(review)>20000:
        raise ValueError('review must be a string up to 20000 characters')
