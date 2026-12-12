"""Контракты результата анализа и ответа клиенту."""
from __future__ import annotations
import re
from typing import Annotated, Literal, Self
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

Sentiment = Literal['positive', 'negative', 'mixed', 'neutral']
Issue = Literal['delivery', 'quality', 'payment', 'service', 'none', 'other']
Action = Literal['thank', 'clarify', 'investigate', 'escalate']
Quote = Annotated[str, Field(min_length=1, max_length=200)]

class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

class ReviewAnalysis(StrictModel):
    sentiment: Sentiment
    issue: Issue
    needs_clarification: bool
    order_id: Annotated[str, Field(pattern=r'^ORD-[0-9]{4}$')] | None
    risk_level: Literal['none', 'high']
    confidence: float = Field(ge=0, le=1, description='Самооценка модели, не калиброванная вероятность')
    evidence: list[Quote] = Field(max_length=3, description='Дословные короткие цитаты из отзыва')
    clarification_reason: Annotated[str, Field(min_length=3, max_length=250)] | None

    @field_validator('clarification_reason')
    @classmethod
    def no_blank_reason(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError('clarification_reason must not be blank')
        return value

    @model_validator(mode='after')
    def consistent_analysis(self, info: ValidationInfo) -> Self:
        if self.needs_clarification != (self.clarification_reason is not None):
            raise ValueError('clarification_reason must be non-null exactly when needs_clarification=true')
        review = (info.context or {}).get('review')
        if review is not None:
            if any(quote not in review for quote in self.evidence):
                raise ValueError('every evidence quote must be a verbatim substring of the review')
            if self.order_id is not None and self.order_id not in review:
                raise ValueError('order_id must occur verbatim in the review')
            if not review.strip() and (self.evidence or not self.needs_clarification):
                raise ValueError('empty review requires clarification and no evidence')
        return self

class ReplyPlan(StrictModel):
    action: Action
    reply: str = Field(min_length=1, max_length=1200)

    @field_validator('reply')
    @classmethod
    def non_blank_reply(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('reply must not be blank')
        return value

    @model_validator(mode='after')
    def action_matches_analysis(self, info: ValidationInfo) -> Self:
        analysis = (info.context or {}).get('analysis')
        if analysis is not None:
            if analysis.needs_clarification and self.action != 'clarify':
                raise ValueError('needs_clarification=true requires action=clarify')
            if not analysis.needs_clarification and analysis.risk_level == 'high' and self.action != 'escalate':
                raise ValueError('high safety risk requires action=escalate')
        return self

class FullReview(ReviewAnalysis):
    action: Action
    reply: str = Field(min_length=1, max_length=1200)

    @model_validator(mode='after')
    def validate_plan(self) -> Self:
        ReplyPlan.model_validate({'action': self.action, 'reply': self.reply}, context={'analysis': self})
        return self
