# app/main.py
from fastapi import FastAPI
from app.routers.predict import router as predict_router

app = FastAPI(
    title="Deteksi Harga Gadai Kendaraan API",
    version="1.0.0"
)

app.include_router(predict_router, prefix="/api")