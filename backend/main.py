import io
import json
from pathlib import Path
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from sklearn.cluster import KMeans
from transformers import CLIPModel, CLIPProcessor
from umap import UMAP

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
FEATURES_FILE = Path("features.json")
DETECTIONS_FILE = Path("detections.json")

# ── CLIP model (ViT-L/14, ~900 MB download on first run) ─────────────────────
MODEL_ID = "openai/clip-vit-large-patch14"
_device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading CLIP ({MODEL_ID}) on {_device}...")
_model = CLIPModel.from_pretrained(MODEL_ID).to(_device).eval()
_processor = CLIPProcessor.from_pretrained(MODEL_ID)
print("CLIP ready.")

# ── Concept vocabulary for cluster labeling ───────────────────────────────────
_CONCEPTS = [
    # people
    "a portrait of a person",
    "a group of people",
    "a child or children",
    "fashion or clothing",
    # nature & outdoors
    "a landscape with nature",
    "forest or trees",
    "ocean, sea, or water",
    "mountains or hills",
    "sky and clouds",
    "flowers or plants",
    "a sunset or sunrise",
    "a field or meadow",
    # built environment
    "a building or architecture",
    "an indoor room or interior",
    "a city street or urban scene",
    "a bridge or infrastructure",
    # animals
    "an animal or wildlife",
    "a pet cat or dog",
    # food & objects
    "food or drink",
    "a vehicle or transportation",
    "technology or devices",
    # art & media
    "artwork or illustration",
    "text or a document",
    "a screenshot or interface",
    "a map or diagram",
    "an abstract pattern or texture",
    # scenes
    "a night scene",
    "sports or physical activity",
    "music or musical instruments",
    "a celebration or event",
]


def _text_embeddings(texts: list[str]) -> np.ndarray:
    tokens = _processor.tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True
    ).to(_device)
    with torch.no_grad():
        text_out = _model.text_model(**tokens, return_dict=True)
        feats = _model.text_projection(text_out.pooler_output)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy()


_concept_embeddings = _text_embeddings(_CONCEPTS)  # (n_concepts, dim)

# ── Per-image classification vocabulary ──────────────────────────────────────
_IMAGE_LABELS = [
    # animals
    "horse", "dog", "cat", "bird", "fish", "cow", "sheep", "bear",
    "lion", "tiger", "elephant", "rabbit", "deer", "fox", "wolf",
    "monkey", "penguin", "dolphin", "whale", "snake", "frog", "butterfly",
    # nature / landscape
    "river", "mountain", "forest", "beach", "ocean", "lake", "waterfall",
    "desert", "valley", "cliff", "field", "garden", "cave", "volcano",
    "sunset", "sunrise", "snow", "rain", "fog", "rainbow",
    # plants
    "flower", "tree", "grass", "mushroom", "cactus", "palm tree",
    # people
    "person", "child", "crowd", "couple", "athlete",
    # food
    "food", "fruit", "bread", "cake", "sushi", "pizza", "ramen",
    # vehicles
    "car", "train", "airplane", "boat", "bicycle", "motorcycle", "bus",
    # places / buildings
    "building", "house", "church", "castle", "bridge", "road",
    "city", "village", "room", "kitchen", "library", "temple",
    # objects
    "book", "phone", "computer", "camera",
    # art / abstract
    "painting", "illustration", "map", "chart", "text",
    # scenes
    "night scene", "fireworks", "concert", "sport", "space", "sky",
]

_label_embeddings = _text_embeddings(_IMAGE_LABELS)  # (n_labels, dim)
print("Label embeddings ready.")


def classify_image(features: np.ndarray, top_k: int = 3) -> list[dict]:
    sims = _label_embeddings @ features
    top_idx = np.argsort(sims)[::-1][:top_k]
    return [
        {"label": _IMAGE_LABELS[i], "conf": round(float(sims[i]), 3)}
        for i in top_idx
    ]


def extract_features(image: Image.Image) -> list[float]:
    inputs = _processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(_device)
    with torch.no_grad():
        vision_out = _model.vision_model(pixel_values=pixel_values, return_dict=True)
        pooled = vision_out.pooler_output          # (1, hidden_dim)
        feats = _model.visual_projection(pooled)   # (1, 512)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy()[0].tolist()


# ── Feature store (persisted to features.json) ───────────────────────────────
_FEAT_DIM: int = _model.config.projection_dim  # 768 for ViT-L/14, 512 for ViT-B/32
_features: dict[str, list[float]] = {}

if FEATURES_FILE.exists():
    try:
        raw = json.loads(FEATURES_FILE.read_text())
        _features = {
            k: v for k, v in raw.items()
            if (UPLOAD_DIR / k).exists() and len(v) == _FEAT_DIM
        }
        discarded = len(raw) - len(_features)
        if discarded:
            print(f"Discarded {discarded} features with wrong dimension (model changed).")
    except Exception:
        _features = {}


_detections: dict[str, list[str]] = {}

if DETECTIONS_FILE.exists():
    try:
        raw = json.loads(DETECTIONS_FILE.read_text())
        _detections = {k: v for k, v in raw.items() if (UPLOAD_DIR / k).exists()}
    except Exception:
        _detections = {}


def _save():
    FEATURES_FILE.write_text(json.dumps(_features))
    DETECTIONS_FILE.write_text(json.dumps(_detections))


# 未分類・旧形式(list[str])の画像を起動時に自動分類
def _needs_reclassify(det: list) -> bool:
    return not det or isinstance(det[0], str)

_stale = [fn for fn in _features if fn not in _detections or _needs_reclassify(_detections[fn])]
if _stale:
    print(f"Classifying {len(_stale)} images...")
    for fn in _stale:
        _detections[fn] = classify_image(np.array(_features[fn]))
    _save()
    print("Classification done.")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/api/images")
def list_images():
    return {"images": list(_features.keys())}


@app.post("/api/images")
async def upload_images(files: List[UploadFile] = File(...)):
    uploaded = []
    for file in files:
        content = await file.read()
        try:
            image = Image.open(io.BytesIO(content)).convert("RGB")
        except Exception:
            continue

        filename = Path(file.filename).name
        dest = UPLOAD_DIR / filename
        if dest.exists():
            stem, ext = Path(filename).stem, Path(filename).suffix
            i = 1
            while dest.exists():
                filename = f"{stem}_{i}{ext}"
                dest = UPLOAD_DIR / filename
                i += 1

        dest.write_bytes(content)
        _features[filename] = extract_features(image)
        feats = np.array(_features[filename])
        _detections[filename] = classify_image(feats)
        uploaded.append(filename)

    _save()
    return {"uploaded": uploaded}


@app.delete("/api/images/{filename}")
def delete_image(filename: str):
    if filename not in _features:
        raise HTTPException(404, "Not found")
    del _features[filename]
    _detections.pop(filename, None)
    _save()
    path = UPLOAD_DIR / filename
    if path.exists():
        path.unlink()
    return {"deleted": filename}


@app.get("/api/map")
def get_map():
    n = len(_features)
    if n == 0:
        return {"points": [], "clusters": []}

    filenames = list(_features.keys())

    if n == 1:
        return {
            "points": [{"filename": filenames[0], "x": 0.5, "y": 0.5}],
            "clusters": [],
        }

    vectors = np.array([_features[f] for f in filenames], dtype=np.float32)
    n_neighbors = max(2, min(15, n - 1))
    embedding = UMAP(
        n_neighbors=n_neighbors,
        n_components=2,
        metric="cosine",
        random_state=42,
    ).fit_transform(vectors)

    # Normalize to [0.05, 0.95]
    for dim in range(2):
        lo, hi = embedding[:, dim].min(), embedding[:, dim].max()
        if hi > lo:
            embedding[:, dim] = 0.05 + 0.9 * (embedding[:, dim] - lo) / (hi - lo)
        else:
            embedding[:, dim] = 0.5

    points = [
        {
            "filename": fn,
            "x": float(embedding[i, 0]),
            "y": float(embedding[i, 1]),
            "objects": _detections.get(fn, []),
        }
        for i, fn in enumerate(filenames)
    ]

    # Cluster in 2D UMAP space so "same color = visually close on map"
    clusters = []
    if n >= 4:
        k = max(2, min(6, n // 3))
        labels_2d = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(embedding)

        # Label each cluster via CLIP concept similarity (original feature space)
        cluster_sims: list[tuple[int, np.ndarray]] = []
        for ci in range(k):
            idxs = [i for i, l in enumerate(labels_2d) if l == ci]
            if not idxs:
                continue
            centroid = vectors[idxs].mean(axis=0)
            centroid = centroid / np.linalg.norm(centroid)
            cluster_sims.append((ci, _concept_embeddings @ centroid))

        # Greedy unique label assignment
        cluster_sims.sort(key=lambda x: x[1].max(), reverse=True)
        used: set[int] = set()
        cluster_label: dict[int, str] = {}
        cluster_conf: dict[int, float] = {}
        for ci, sims in cluster_sims:
            for idx in np.argsort(sims)[::-1]:
                if idx not in used:
                    used.add(idx)
                    cluster_label[ci] = _CONCEPTS[idx]
                    cluster_conf[ci] = float(sims[idx])
                    break

        for ci, _ in cluster_sims:
            members = [fn for fn, l in zip(filenames, labels_2d) if l == ci]
            if members:
                clusters.append({
                    "id": ci,
                    "label": cluster_label[ci],
                    "confidence": round(cluster_conf[ci], 3),
                    "members": members,
                })

    return {"points": points, "clusters": clusters}


app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
