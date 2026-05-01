import uvicorn
import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from database import models, core
from api import endpoints

# --- CẤU HÌNH THƯ MỤC ---
DIRS = [
    "static/input/website",
    "static/input/iot",
    "static/output/website",
    "static/output/iot"
]

# Tạo các thư mục nếu chưa có
for d in DIRS:
    os.makedirs(d, exist_ok=True)

# Tạo bảng Database
models.Base.metadata.create_all(bind=core.engine)

app = FastAPI(title="IoT AI System")

# CORS
allowed_origins_env = os.getenv("CORS_ALLOW_ORIGINS", "https://blue-wave.software")
allowed_origins = [origin.strip() for origin in allowed_origins_env.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount thư mục static
app.mount("/static", StaticFiles(directory="static"), name="static")

app.include_router(endpoints.router, prefix="/api")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)