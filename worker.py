"""Worker automático de montaje facial (FastAPI + MediaPipe + OpenCV).

Arranque:  uvicorn worker:app --host 0.0.0.0 --port 8001 --workers 1
"""
import logging
import os
import threading
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import Response

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("worker")

WORKER_TOKEN = os.environ.get("WORKER_TOKEN", "").strip()
MODEL_PATH = Path(os.environ.get("FACE_MODEL_PATH", "/tmp/face_landmarker.task"))
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
]

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
_lock = threading.Lock()
_landmarker = None


def _get_landmarker():
    global _landmarker
    if _landmarker is not None:
        return _landmarker
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
        log.info("Descargando modelo FaceLandmarker a %s", MODEL_PATH)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    opts = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.IMAGE,
        num_faces=6,
        min_face_detection_confidence=0.25,
        min_face_presence_confidence=0.25,
    )
    _landmarker = FaceLandmarker.create_from_options(opts)
    return _landmarker


def _decode_image(data: bytes) -> np.ndarray | None:
    if not data:
        return None
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    max_side = 3200
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def _detect_face(bgr: np.ndarray) -> np.ndarray | None:
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    with _lock:
        res = _get_landmarker().detect(mp_img)
    if not res.face_landmarks:
        return None
    best = None
    best_score = -1.0
    for lm in res.face_landmarks:
        pts = np.array([[p.x * w, p.y * h] for p in lm[:468]], dtype=np.float32)
        bw = max(1.0, float(pts[:, 0].max() - pts[:, 0].min()))
        bh = max(1.0, float(pts[:, 1].max() - pts[:, 1].min()))
        score = bw * bh
        if score > best_score:
            best_score = score
            best = pts
    return best


def _warp_triangle(src: np.ndarray, dst: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray):
    r1 = cv2.boundingRect(np.float32([t_src]))
    r2 = cv2.boundingRect(np.float32([t_dst]))
    if r1[2] <= 1 or r1[3] <= 1 or r2[2] <= 1 or r2[3] <= 1:
        return

    sh, sw = src.shape[:2]
    dh, dw = dst.shape[:2]
    x1, y1, w1, h1 = r1
    x2, y2, w2, h2 = r2
    if x1 < 0 or y1 < 0 or x1 + w1 > sw or y1 + h1 > sh:
        return
    if x2 < 0 or y2 < 0 or x2 + w2 > dw or y2 + h2 > dh:
        return

    t1_rect = np.array([[(t_src[i][0] - x1), (t_src[i][1] - y1)] for i in range(3)], dtype=np.float32)
    t2_rect = np.array([[(t_dst[i][0] - x2), (t_dst[i][1] - y2)] for i in range(3)], dtype=np.float32)

    mat = cv2.getAffineTransform(t1_rect, t2_rect)
    warped = cv2.warpAffine(
        src[y1:y1 + h1, x1:x1 + w1],
        mat,
        (w2, h2),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    mask = np.zeros((h2, w2, 1), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(np.round(t2_rect)), (1.0,), lineType=cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)[..., None]

    roi = dst[y2:y2 + h2, x2:x2 + w2].astype(np.float32)
    dst[y2:y2 + h2, x2:x2 + w2] = np.clip(
        roi * (1.0 - mask) + warped.astype(np.float32) * mask, 0, 255
    ).astype(np.uint8)


def _match_ycc(src_bgr: np.ndarray, dst_bgr: np.ndarray, mask: np.ndarray, strength: float = 0.88) -> np.ndarray:
    src_ycc = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    dst_ycc = cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    idx = mask > 180
    if np.count_nonzero(idx) < 80:
        return src_bgr
    for c in range(3):
        s_vals = src_ycc[:, :, c][idx]
        d_vals = dst_ycc[:, :, c][idx]
        s_mean, s_std = float(s_vals.mean()), max(1e-3, float(s_vals.std()))
        d_mean, d_std = float(d_vals.mean()), max(1e-3, float(d_vals.std()))
        ratio = float(np.clip(d_std / s_std, 0.55, 1.5))
        adj = (
            (src_ycc[:, :, c] - s_mean) * (1.0 + (ratio - 1.0) * strength)
            + s_mean
            + (d_mean - s_mean) * strength
        )
        src_ycc[:, :, c] = np.clip(adj, 0, 255)
    return cv2.cvtColor(src_ycc.astype(np.uint8), cv2.COLOR_YCrCb2BGR)


def _swap_faces(base_bgr: np.ndarray, face_bgr: np.ndarray) -> bytes:
    lm_base = _detect_face(base_bgr)
    lm_face = _detect_face(face_bgr)
    if lm_base is None or lm_face is None:
        raise ValueError("No se detectó rostro claro en una de las dos fotos.")

    hull_idx = cv2.convexHull(lm_base[OVAL].astype(np.int32), returnPoints=False).flatten()
    pts_base = lm_base[OVAL][hull_idx]
    pts_face = lm_face[OVAL][hull_idx]

    rect = cv2.boundingRect(np.float32([pts_base]))
    rx, ry, rw, rh = rect
    pad = max(10, int(max(rw, rh) * 0.15))
    sub_rect = (
        max(0, rx - pad),
        max(0, ry - pad),
        min(base_bgr.shape[1] - max(0, rx - pad), rw + 2 * pad),
        min(base_bgr.shape[0] - max(0, ry - pad), rh + 2 * pad),
    )
    subdiv = cv2.Subdiv2D(sub_rect)
    for p in pts_base:
        x = float(np.clip(p[0], sub_rect[0], sub_rect[0] + sub_rect[2] - 1.0))
        y = float(np.clip(p[1], sub_rect[1], sub_rect[1] + sub_rect[3] - 1.0))
        subdiv.insert((x, y))

    tris = subdiv.getTriangleList()
    warped_face = base_bgr.copy()

    for t in tris:
        t_pts = [
            np.array([t[0], t[1]], dtype=np.float32),
            np.array([t[2], t[3]], dtype=np.float32),
            np.array([t[4], t[5]], dtype=np.float32),
        ]
        idxs = []
        ok_tri = True
        for p in t_pts:
            dists = np.linalg.norm(pts_base - p, axis=1)
            j = int(np.argmin(dists))
            if dists[j] > 4.0:
                ok_tri = False
                break
            idxs.append(j)
        if ok_tri and len(set(idxs)) == 3:
            _warp_triangle(face_bgr, warped_face, pts_face[idxs], pts_base[idxs])

    mask = np.zeros(base_bgr.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.round(pts_base)), 255)
    k_erode = max(5, int(rw * 0.045) | 1)
    mask_eroded = cv2.erode(mask, np.ones((k_erode, k_erode), np.uint8), iterations=1)

    warped_matched = _match_ycc(warped_face, base_bgr, mask_eroded, strength=0.88)

    bx, by, bw, bh = cv2.boundingRect(mask_eroded)
    if bw <= 4 or bh <= 4:
        raise ValueError("Máscara facial demasiado pequeña para fusionar.")
    center = (bx + bw // 2, by + bh // 2)

    try:
        out = cv2.seamlessClone(warped_matched, base_bgr, mask_eroded, center, cv2.NORMAL_CLONE)
    except cv2.error:
        out = cv2.seamlessClone(warped_matched, base_bgr, mask_eroded, center, cv2.MIXED_CLONE)

    blur = cv2.GaussianBlur(out, (0, 0), 1.0)
    out = cv2.addWeighted(out, 1.12, blur, -0.12, 0)

    ok, enc = cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("Error codificando PNG final.")
    return enc.tobytes()


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.post("/swap")
async def swap(
    base: UploadFile = File(...),
    face: UploadFile = File(...),
    authorization: str = Header(""),
):
    if WORKER_TOKEN and authorization != f"Bearer {WORKER_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")
    b_img = _decode_image(await base.read())
    f_img = _decode_image(await face.read())
    if b_img is None or f_img is None:
        raise HTTPException(status_code=400, detail="Imágenes inválidas")
    try:
        png = _swap_faces(b_img, f_img)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        log.exception("Fallo interno en swap")
        raise HTTPException(status_code=500, detail=f"Error interno: {e}")
    return Response(content=png, media_type="image/png")
