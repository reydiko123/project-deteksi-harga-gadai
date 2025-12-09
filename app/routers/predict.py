# app/routers/predict.py
from fastapi import APIRouter, UploadFile, File
from PIL import Image
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt

from app.models.yolo_clip import models
from app.models.price_loader import price_db
from app.schemas.prediction_schema import PredictionResponse, DamageBox
from app.utils.image_utils import crop_image

router = APIRouter()

labels_clip = [
    "Honda Jazz Gen1 GD3 2004–2008",
    "Honda Jazz Gen2 GE8 2008–2014",
    "Honda Jazz Gen3 GK5 2014–2021",
    "Toyota Yaris Gen1 Bakpao 2006",
    "Toyota Yaris Gen2 Lele 2014",
    "Toyota Yaris Gen3 Joker/Heykers 2020",
    "Toyota Yaris Gen4 GR Sport 2021"
]

damage_names = {
    0: "korosi",
    1: "lampu_pecah",
    2: "lecet",
    3: "penyok"
}

poin_map = {
    0: 4,
    1: 3,
    2: 1,
    3: 2
}

router = APIRouter(prefix="/predict")
@router.post("/")
async def predict_vehicle(image: UploadFile = File(...)):

    pil_img = Image.open(image.file).convert("RGB")

    # ===== YOLO kendaraan =====
    res = models.yolo_kendaraan.predict(pil_img, imgsz=640, conf=0.25, verbose=False)[0]

    TARGET_CLASSES = [0, 1]  # car, motorbike
    det_box = None

    for box in res.boxes:
        if int(box.cls.cpu()) in TARGET_CLASSES:
            det_box = box
            break

    if det_box is None:
        det_box = res.boxes[0]

    xyxy = det_box.xyxy[0].cpu().numpy().astype(int)
    x1, y1, x2, y2 = xyxy

    cropped = crop_image(pil_img, xyxy)

    # ===== CLIP predict model =====
    inputs = models.clip_processor(
        text=labels_clip,
        images=cropped,
        return_tensors="pt",
        padding=True
    ).to(models.device)

    with torch.no_grad():
        img_emb = models.clip_model.get_image_features(inputs["pixel_values"])
        txt_emb = models.clip_model.get_text_features(inputs["input_ids"])

    img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
    txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)

    similarity = (img_emb @ txt_emb.T).squeeze(0).cpu().numpy()
    probs = np.exp(similarity * 10) / np.exp(similarity * 10).sum()

    best_label = labels_clip[np.argmax(probs)]
    confidence = float(probs[np.argmax(probs)])

    # harga dasar
    est_price = price_db.get_price(best_label)

    # ===== YOLO kondisi =====
    res_kond = models.yolo_kondisi.predict(cropped, imgsz=640, conf=0.2, verbose=False)[0]

    total_points = 0
    detected_names = []
    damage_boxes = []

    for box in res_kond.boxes:
        cls = int(box.cls.cpu())
        name = damage_names.get(cls, "damage")

        dx1, dy1, dx2, dy2 = box.xyxy[0].cpu().numpy().astype(int)

        detected_names.append(name)
        total_points += poin_map.get(cls, 0)

        damage_boxes.append(DamageBox(
            class_name=name,
            box=[int(dx1), int(dy1), int(dx2), int(dy2)]
        ))

    # kondisi kategori
    if total_points <= 2:
        kategori = "Bagus"
        multiplier = 1.0
    elif total_points <= 5:
        kategori = "Biasa"
        multiplier = 0.85
    else:
        kategori = "Buruk"
        multiplier = 0.70

    final_price = int(est_price * multiplier) if est_price else None

    return PredictionResponse(
        predicted_model=best_label,
        confidence=confidence,
        estimated_price_base=est_price,
        damage_points=total_points,
        damage_classes_detected=detected_names,
        condition_category=kategori,
        condition_multiplier=multiplier,
        final_estimated_price=final_price,
        detection_box=[x1, y1, x2, y2],
        damage_boxes=damage_boxes
    )