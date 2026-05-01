from sqlalchemy import Column, Integer, Float, String, DateTime, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from datetime import datetime
from .core import Base


# Bảng Thiết Bị
class Device(Base):
    __tablename__ = "devices"
    device_id = Column(String, primary_key=True, index=True)

    # --- TRẠNG THÁI ---
    flood_label = Column(String)
    location = Column(String)

    # --- TỌA ĐỘ ---
    latitude = Column(Float, nullable=True)  # Vĩ độ
    longitude = Column(Float, nullable=True)  # Kinh độ

    is_active = Column(Boolean, default=True)

    # Quan hệ 1-n
    logs = relationship("DetectionLog", back_populates="device")

# Bảng Nhật Ký
class DetectionLog(Base):
    __tablename__ = "detection_logs"
    id = Column(Integer, primary_key=True, index=True)
    device_id = Column(String, ForeignKey("devices.device_id"))

    # Ghi chú của người dân
    comment = Column(String, nullable = True)

    # Kết quả
    label_level = Column(String)
    flood_score = Column(Float)
    confidence_score = Column(Float)

    # Đường dẫn ảnh
    image_path = Column(String, nullable = True)
    original_image_path = Column(String, nullable=True)
    timestamp = Column(DateTime, default=datetime.now)

    # Vị trí
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)

    device = relationship("Device", back_populates="logs")