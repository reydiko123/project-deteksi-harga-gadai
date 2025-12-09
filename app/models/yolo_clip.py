# app/models/yolo_clip.py
from ultralytics import YOLO
from transformers import CLIPProcessor, CLIPModel
import torch

class ModelLoader:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load YOLO
        self.yolo_kendaraan = YOLO("app/best_model/kendaraan_best.pt")
        self.yolo_kondisi = YOLO("app/best_model/kondisi_best.pt")

        # CLIP
        self.clip_model = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32"
        ).to(self.device)

        self.clip_processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )

models = ModelLoader()