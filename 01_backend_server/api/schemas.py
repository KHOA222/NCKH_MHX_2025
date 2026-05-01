from pydantic import BaseModel
from datetime import datetime
from typing import Optional

class DeviceDisplay(BaseModel):
    device_id: str
    location: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    flood_label: Optional[str] = None
    is_active: bool

    class Config:
        orm_mode = True


class DetectionLogDisplay(BaseModel):
    device_id: str
    comment: str
    label_level: str
    flood_score: float
    confidence_score: float
    image_path: str
    created_at: datetime
    latitude: float
    longitude: float

    class Config:
        orm_mode = True