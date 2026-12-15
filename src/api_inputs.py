"""HTTP input schemas for local inference."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.lr_bundle import (BATCH_LIMIT, LEAD_LIMIT, LR_NAME, THRESHOLD_MAX, THRESHOLD_MIN,
                           TITLE_LIMIT)

Sensitivity = Annotated[float, Field(strict=True, ge=THRESHOLD_MIN, le=THRESHOLD_MAX)]


class InputThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    full: Sensitivity | None = None
    masked: Sensitivity | None = None


class ModelPolicyRequest(BaseModel):
    model_choice: str = LR_NAME
    sensitivity: Sensitivity | None = None
    thresholds: InputThresholds | None = None

    @model_validator(mode="after")
    def require_one_policy(self):
        if self.sensitivity is not None and self.thresholds is not None:
            raise ValueError("Dùng sensitivity hoặc thresholds.")
        return self

    def overrides(self):
        return self.thresholds.model_dump() if self.thresholds is not None else None


class ArticleInput(BaseModel):
    title: str = Field(...,max_length=TITLE_LIMIT)
    lead_paragraph: str | None = Field("",max_length=LEAD_LIMIT)

    @field_validator("title")
    @classmethod
    def require_title(cls,value):
        if not value.strip():
            raise ValueError("Tiêu đề phải có nội dung.")
        return value


class SinglePredictRequest(ArticleInput, ModelPolicyRequest):
    pass


class BatchArticleItem(ArticleInput):
    id: str = Field(...,max_length=128)

    @field_validator("id")
    @classmethod
    def require_id(cls,value):
        if not value.strip():
            raise ValueError("ID bài báo phải có nội dung.")
        return value


class BatchPredictRequest(ModelPolicyRequest):
    items: list[BatchArticleItem] = Field(min_length=1,max_length=BATCH_LIMIT)


class UrlExtractRequest(ModelPolicyRequest):
    url: str = Field(...,max_length=2048)
