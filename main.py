import os
import random
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from PIL import Image

from model import load_model, predict

IMAGE_BASE = "static/image"

ml_model = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_model["classifier"] = load_model()
    yield
    ml_model.clear()


app = FastAPI(title="Cloud Classification API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
async def classify_cloud(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="이미지 파일만 업로드 가능합니다.")

    contents = await file.read()
    try:
        image = Image.open(BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="이미지를 읽을 수 없습니다.")

    result = predict(ml_model["classifier"], image)
    return result


@app.get("/sample/{category}")
async def get_sample(category: str):
    category_path = os.path.join(IMAGE_BASE, category)
    if not os.path.isdir(category_path):
        raise HTTPException(status_code=404, detail="카테고리를 찾을 수 없습니다.")

    subcategories = sorted([
        d for d in os.listdir(category_path)
        if os.path.isdir(os.path.join(category_path, d))
    ])
    if not subcategories:
        raise HTTPException(status_code=404, detail="서브카테고리가 없습니다.")

    items = []
    for sub in subcategories:
        sub_path = os.path.join(category_path, sub)
        images = [f for f in os.listdir(sub_path) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        if images:
            items.append({
                "subcategory": sub,
                "image_url": f"/static/image/{category}/{sub}/{random.choice(images)}",
            })

    return {"samples": items}
