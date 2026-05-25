from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class ExtractedRecord(BaseModel):
    brand: str = Field(default="NA")
    age: str = Field(default="NA")
    step_therapy_requirements_documented_in_policy: str = Field(default="NA")
    number_of_steps_through_brands: str = Field(default="NA")
    number_of_steps_through_generic: str = Field(default="NA")
    step_through_phototherapy: str = Field(default="NA")
    tb_test_required: str = Field(default="NA")
    quantity_limits: str = Field(default="NA")
    specialist_types: str = Field(default="NA")
    initial_authorization_duration_in_months: str = Field(default="NA")
    reauthorization_duration_in_months: str = Field(default="NA")
    reauthorization_required: str = Field(default="NA")
    reauthorization_requirements_documented_in_policy: str = Field(default="NA")


class ExtractedResponse(BaseModel):
    records: List[ExtractedRecord] = Field(default_factory=list)
