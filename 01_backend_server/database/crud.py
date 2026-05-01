from sqlalchemy.orm import Session
from . import models

def get_all_devices(db: Session):
    return db.query(models.Device).all()

# 1. Ghi dữ liệu cho IOT
def create_detection_log(db: Session, device_id: str, label: str, flood_score: float, confidence: float, image_path: str):
    db_log = models.DetectionLog(
        device_id=device_id,
        label_level=label,
        flood_score= flood_score,
        confidence_score=confidence,
        image_path=image_path
    )
    db.add(db_log)
    db.commit()
    db.refresh(db_log)
    return db_log

# 2. Web đọc dữ liệu
def get_logs(db: Session, skip: int = 0, limit: int = 100):
    logs = db.query(models.DetectionLog) \
        .join(models.Device, models.DetectionLog.device_id == models.Device.device_id) \
        .order_by(models.DetectionLog.timestamp.desc()) \
        .offset(skip).limit(limit).all()

    result = []
    for log in logs:
        result.append({
            "id": log.id,
            "device_id": log.device_id,
            "comment": log.comment,
            "label_level": log.label_level,
            "flood_score": log.flood_score,
            "confidence_score": log.confidence_score,
            "image_path": log.image_path,
            "original_image_path": log.original_image_path,
            "created_at": log.timestamp,
            "latitude": log.device.latitude if log.device else None,
            "longitude": log.device.longitude if log.device else None
        })
    return result

def get_logs_by_device(db: Session, device_id: str, limit: int = 50):
    return (
        db.query(models.DetectionLog)\
             .filter(models.DetectionLog.device_id == device_id)\
             .order_by(models.DetectionLog.timestamp.desc())\
             .limit(limit)\
             .all()
    )