# app/schemas/prediction_schema.py
from pydantic import BaseModel
from typing import List

class DamageBox(BaseModel):
    class_name: str
    box: List[int]

class PredictionResponse(BaseModel):
    predicted_model: str
    confidence: float
    estimated_price_base: int | None
    damage_points: int
    damage_classes_detected: List[str]
    condition_category: str
    condition_multiplier: float
    final_estimated_price: int | None
    detection_box: List[int]
    damage_boxes: List[DamageBox]
