# app/utils/image_utils.py
from PIL import Image
import numpy as np
import cv2

def crop_image(image: Image.Image, xyxy):
    x1, y1, x2, y2 = xyxy
    return image.crop((x1, y1, x2, y2))

def pil_to_cv2(img: Image.Image):
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)