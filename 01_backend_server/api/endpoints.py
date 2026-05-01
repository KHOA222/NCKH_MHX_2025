from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, Query, status
from sqlalchemy.orm import Session
from typing import List, Optional
import shutil
import os
import uuid
from pydantic import BaseModel
from sqlalchemy import desc

from database import crud, core, models
from . import schemas
from ai_inferences.predictor import predictor

router = APIRouter()


# ============================================================
# TẠO THƯ MỤC input/output
# ============================================================
def setup_folders(source_type: str):
    """
    Tạo thư mục riêng biệt dựa trên nguồn (iot hoặc website)
    """
    input_dir = f"static/input/{source_type}"
    output_dir = f"static/output/{source_type}"

    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    return input_dir, output_dir


# ============================================================
# 1. API CHO IOT
# ============================================================
@router.post("/upload-detection/", response_model=schemas.DetectionLogDisplay)
def upload_detection(
        device_id: str = Form(...),
        label: str = Form(None),
        score: float = Form(None),
        file: UploadFile = File(...),
        db: Session = Depends(core.get_db)
):
    # --- A. ĐỊNH DANH NGUỒN LÀ IOT ---
    SOURCE_TYPE = "iot"
    input_folder, output_folder = setup_folders(SOURCE_TYPE)

    # --- B. LƯU FILE GỐC VÀO THƯ MỤC IOT ---
    file_extension = file.filename.split(".")[-1]
    unique_filename = f"{uuid.uuid4()}.{file_extension}"

    input_path = os.path.join(input_folder, unique_filename)
    output_path = os.path.join(output_folder, unique_filename)

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # --- C. CHẠY AI (INPUT IOT -> OUTPUT IOT) ---
    print(f"[IoT] Đang xử lý ảnh từ Camera {device_id}...")
    label_level, flood_score, ai_score = predictor.process_image(input_path, output_path)

    # --- D. LƯU DATABASE ---
    final_image_url = f"/{output_folder}/{unique_filename}"

    # Ưu tiên nhãn AI nếu IoT không gửi kèm label cứng
    final_label = label if label else label_level
    final_score = score if score is not None else ai_score

    return crud.create_detection_log(
        db,
        device_id=device_id,
        label=final_label,
        flood_score=flood_score,
        confidence=final_score,
        image_path=final_image_url
    )


# ============================================================
# 2. API CHO WEBSITE (Người dân báo cáo thủ công)
# ============================================================
@router.post("/report-manual/")
async def create_manual_report(
        lat: float = Form(...),
        lon: float = Form(...),
        comment: str = Form(...),
        file: UploadFile = File(...),
        db: Session = Depends(core.get_db)
):
    # --- A. ĐỊNH DANH NGUỒN LÀ WEBSITE ---
    SOURCE_TYPE = "website"
    input_folder, output_folder = setup_folders(SOURCE_TYPE)

    if not file.filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        return {"error": "File không phải ảnh"}

    # --- B. LƯU FILE GỐC VÀO THƯ MỤC WEBSITE ---
    file_extension = file.filename.split(".")[-1]
    unique_filename = f"manual_{uuid.uuid4()}.{file_extension}"

    input_path = os.path.join(input_folder, unique_filename)
    output_path = os.path.join(output_folder, unique_filename)

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # --- C. CHẠY AI (INPUT WEB -> OUTPUT WEB) ---
    print(f"[Web] Đang xử lý báo cáo từ người dân...")
    result = predictor.process_image(input_path, output_path)

    if not result:
        raise HTTPException(
            status_code=400,
            detail="Ảnh không hợp lệ hoặc không nhận diện được vùng ngập"
        )

    label_level, flood_score, ai_score = result

    original_image_url = f"/{input_folder}/{unique_filename}"
    final_image_url = f"/{output_folder}/{unique_filename}"

    # --- D. TẠO THIẾT BỊ ẢO & GHI LOG ---
    device_id = f"manual_{uuid.uuid4().hex[:8]}"

    # Tạo Device
    new_device = models.Device(
        device_id=device_id,
        flood_label=label_level,
        location=f"Điểm báo cáo ({lat:.4f}, {lon:.4f})",
        latitude=lat,
        longitude=lon,
        is_active=True
    )
    db.add(new_device)
    db.commit()

    new_log = models.DetectionLog(
        device_id=device_id,
        comment=comment,
        label_level=label_level,
        flood_score = flood_score,
        confidence_score=ai_score,  # Dùng độ tin cậy của AI
        image_path=final_image_url,  # Ảnh đã được AI vẽ khung
        original_image_path=original_image_url,
        latitude=lat,
        longitude=lon
    )

    db.add(new_log)
    db.commit()
    db.refresh(new_log)

    return {
        "status": "success",
        "device_id": device_id,
        "log_id": new_log.id,
        "ai_result": label_level,
        "flood_score": flood_score,
        "image_url": final_image_url,
        "original_image": original_image_url
    }


# ============================================================
# 3. CÁC API KHÁC
# ============================================================
class DeviceUpdate(BaseModel):
    device_id: str
    lat: float
    lon: float
    name: str


@router.post("/update-device-location/")
def update_device_location(data: DeviceUpdate, db: Session = Depends(core.get_db)):
    device = db.query(models.Device).filter(models.Device.device_id == data.device_id).first()
    if not device:
        device = models.Device(device_id=data.device_id, location="", is_active=True)
        db.add(device)

    device.latitude = data.lat
    device.longitude = data.lon
    db.commit()
    return {"message": "Cập nhật vị trí thành công"}


@router.get("/devices/", response_model=List[schemas.DeviceDisplay])
def read_devices(db: Session = Depends(core.get_db)):
    return crud.get_all_devices(db)


@router.get("/logs/", response_model=List[schemas.DetectionLogDisplay])
def read_logs(skip: int = 0, limit: int = 1000, db: Session = Depends(core.get_db)):
    return crud.get_logs(db, skip, limit)

@router.delete("/delete-log-by-coords/")
def delete_log_by_coords(
    lat: float = Query(..., description="Vĩ độ điểm"),
    lon: float = Query(..., description="Kinh độ điểm"),
    device_id: str = Query(..., description="ID thiết bị hoặc báo cáo"),
    db: Session = Depends(core.get_db),
    delete_all: Optional[bool] = Query(False, description="Xóa tất cả log trùng tọa độ/device hay chỉ log mới nhất")
):
    """
    Xóa log dựa trên: lat, lon, device_id.
    - Nếu delete_all=False: chỉ xóa log mới nhất (timestamp cao nhất)
    - Nếu delete_all=True: xóa tất cả log trùng tọa độ/device
    """
    query = db.query(models.DetectionLog).filter(
        models.DetectionLog.latitude == lat,
        models.DetectionLog.longitude == lon,
    )

    if delete_all:
        logs = query.all()
    else:
        logs = [query.order_by(desc(models.DetectionLog.timestamp)).first()]

    logs = [log for log in logs if log is not None]

    if not logs:
        raise HTTPException(status_code=404, detail="Không tìm thấy log phù hợp")

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    deleted_logs_info = []

    for log in logs:
        # Xóa ảnh đã xử lý
        if log.image_path:
            img_path = os.path.join(BASE_DIR, log.image_path.lstrip("/"))
            if os.path.exists(img_path):
                os.remove(img_path)

        # Xóa ảnh gốc
        if log.original_image_path:
            orig_path = os.path.join(BASE_DIR, log.original_image_path.lstrip("/"))
            if os.path.exists(orig_path):
                os.remove(orig_path)

        deleted_logs_info.append({"log_id": log.id, "timestamp": log.timestamp})
        db.delete(log)

    db.commit()

    return {
        "status": "success",
        "message": f"Đã xóa {len(deleted_logs_info)} log cho {device_id} tại ({lat}, {lon})",
        "deleted_logs": deleted_logs_info
    }