from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flats_occupied: int = Field(..., ge=0)
    temp_c: float = Field(..., le=70)
    garden_area_m2: float = Field(..., ge=0)
    tank_level_morning_pct: float = Field(..., ge=0, le=100)
    leak_complaints: int = Field(..., ge=0)
    supply_hours: float = Field(..., ge=0)
    supply_source: str = Field(..., min_length=1)
    tower: str = Field(..., min_length=1)


class PredictResponse(BaseModel):
    prediction: float
    model_version: str
