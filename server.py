"""Bot + Mini App «Montaje facial» en modo viaje automático."""
import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qsl

import httpx
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
PUBLIC_URL = os.environ.get("PUBLIC_URL", "").rstrip("/")
TG_API = os.environ.get("TELEGRAM_API", "https://api.telegram.org")
WORKER_URL = os.environ.get("WORKER_URL", "http://127.0.0.1:8001/swap").strip()
WORKER_TOKEN = os.environ.get("WORKER_TOKEN", "").strip()
SEND_DOCUMENT = os.environ.get("SEND_DOCUMENT", "1") == "1"

WEBHOOK_SECRET = hashlib.sha256(("wh:" + BOT_TOKEN).encode()).hexdigest()[:32]
INDEX = Path(__file__).parent / "static" / "index.html"

MAX_PHOTO = 10 * 1024 * 1024
MAX_ORIG = 45 * 1024 * 1024
MAX_AGE = 24 * 3600
COOLDOWN = 1.5
PENDING_TTL = 900

_last: dict[int, float] = {}
_pending: dict[int, dict] = {}
_chat_locks: dict[int, asyncio.Lock] = {}
_albums: dict[str, list[dict]] = {}
_album_tasks: dict[str, asyncio.Task] = {}
_state_lock = asyncio.Lock()

log = logging.getLogger("montaje")
logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)


def _lock_for(chat_id: int) -> asyncio.Lock:
    lock = _chat_locks.get(chat_id)
    if lock is None:
        lock = asyncio.Lock()
        _chat_locks[chat_id] = lock
    return lock


def validate_init_data(init_data: str, token: str, max_age: int = MAX_AGE):
    if not init_data or not token:
        return None
    pairs = dict(parse_qsl(init_data, keep_blank_values=True))
    received = pairs.pop("hash", None)
    if not received:
        return None
    check = "\n".join(f"{k}={v}" for k, v in sorted(pairs.items()))
    secret = hmac.new(b"WebAppData", token.encode(), hashlib.sha256).digest()
    calc = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(calc, received):
        return None
    try:
        age = time.time() - int(pairs.get("auth_date", "0"))
        user = json.loads(pairs["user"])
    except (ValueError, KeyError, json.JSONDecodeError):
        return None
    if age > max_age or age < -60 or not isinstance(user, dict) or "id" not in user:
        return None
    return user


async def tg_call(client: httpx.AsyncClient, method: str, **kw):
    return await client.post(f"{TG_API}/bot{BOT_TOKEN}/{method}", **kw)


def _kind(data: bytes):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png", "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpg", "image/jpeg"
    return None


def _cleanup_pending():
    now = time.time()
    for k in [k for k, v in _pending.items() if now - v["ts"] > PENDING_TTL]:
        _pending.pop(k, None)


async def _download_tg_file(client: httpx.AsyncClient, file_id: str) -> bytes | None:
    r = await tg_call(client, "getFile", json={"file_id": file_id})
    if r.status_code != 200:
        return None
    fpath = ((r.json() or {}).get("result") or {}).get("file_path")
    if not fpath:
        return None
    dl = await client.get(f"{TG_API}/file/bot{BOT_TOKEN}/{fpath}")
    return dl.content if dl.status_code == 200 else None


async def _call_worker_with_retry(base_bytes: bytes, face_bytes: bytes) -> tuple[bytes | None, str]:
    headers = {"Authorization": f"Bearer {WORKER_TOKEN}"} if WORKER_TOKEN else {}
    last_err = "sin respuesta del worker"
    async with httpx.AsyncClient(timeout=300) as wc:
        for attempt in range(1, 3):
            try:
                resp = await wc.post(
                    WORKER_URL,
                    files={
                        "base": ("base.jpg", base_bytes, "image/jpeg"),
                        "face": ("face.jpg", face_bytes, "image/jpeg"),
                    },
                    headers=headers,
                )
                if resp.status_code == 200 and resp.content:
                    return resp.content, ""
                if resp.status_code == 422:
                    detail = (resp.json() or {}).get("detail", "No se detectó rostro.")
                    return None, str(detail)
                last_err = f"HTTP {resp.status_code}"
            except Exception as e:
                last_err = str(e)
            await asyncio.sleep(1.5 * attempt)
    return None, last_err


async def _process_pair(chat_id: int, base_bytes: bytes, face_bytes: bytes, doc_mode: bool):
    async with _lock_for(chat_id):
        async with httpx.AsyncClient(timeout=180) as tc:
            await tg_call(tc, "sendChatAction", data={"chat_id": chat_id, "action": "upload_photo"})
            out, err = await _call_worker_with_retry(base_bytes, face_bytes)
            if not out:
                markup = (
                    {"inline_keyboard": [[{"text": "Abrir editor manual", "web_app": {"url": PUBLIC_URL}}]]}
                    if PUBLIC_URL else None
                )
                payload = {
                    "chat_id": chat_id,
                    "text": f"No pude completarlo automático ({err}). Puedes ajustar el rostro en la app:",
                }
                if markup:
                    payload["reply_markup"] = markup
                await tg_call(tc, "sendMessage", json=payload)
                return

            ext, mime = _kind(out) or ("png", "image/png")
            r_photo = await tg_call(
                tc,
                "sendPhoto",
                data={"chat_id": chat_id, "caption": "Montaje listo."},
                files={"photo": (f"montaje.{ext}", out, mime)},
            )
            if doc_mode or r_photo.status_code != 200:
                await tg_call(
                    tc,
                    "sendDocument",
                    data={"chat_id": chat_id, "caption": "Original sin compresión"},
                    files={"document": (f"montaje.{ext}", out, mime)},
                )


async def _flush_album(group_id: str):
    await asyncio.sleep(1.5)
    async with _state_lock:
        items = _albums.pop(group_id, [])
        _album_tasks.pop(group_id, None)
    if not items:
        return
    chat_id = items[0]["chat_id"]
    async with httpx.AsyncClient(timeout=120) as tc:
        if len(items) < 2:
            data = await _download_tg_file(tc, items[0]["file_id"])
            if data:
                _pending[chat_id] = {"photo": data, "ts": time.time(), "doc_mode": SEND_DOCUMENT}
                await tg_call(tc, "sendMessage", json={
                    "chat_id": chat_id,
                    "text": "Foto 1 (modelo) guardada. Envía la 2ª foto (rostro).",
                })
            return
        b_bytes = await _download_tg_file(tc, items[0]["file_id"])
        f_bytes = await _download_tg_file(tc, items[1]["file_id"])
        if not b_bytes or not f_bytes:
            await tg_call(tc, "sendMessage", json={"chat_id": chat_id, "text": "Error descargando el álbum."})
            return
        await tg_call(tc, "sendMessage", json={"chat_id": chat_id, "text": "Procesando montaje…"})
    asyncio.create_task(_process_pair(chat_id, b_bytes, f_bytes, SEND_DOCUMENT))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not BOT_TOKEN:
        log.warning("Falta BOT_TOKEN.")
    elif PUBLIC_URL:
        try:
            async with httpx.AsyncClient(timeout=20) as c:
                r1 = await tg_call(c, "setWebhook", json={
                    "url": f"{PUBLIC_URL}/webhook/{WEBHOOK_SECRET}",
                    "allowed_updates": ["message"],
                })
                r2 = await tg_call(c, "setChatMenuButton", json={"menu_button": {
                    "type": "web_app", "text": "Montaje facial", "web_app": {"url": PUBLIC_URL},
                }})
                log.info("setWebhook %s · setChatMenuButton %s", r1.status_code, r2.status_code)
        except Exception as e:
            log.error("No se pudo configurar el bot: %s", e)
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/")
async def index():
    return FileResponse(INDEX, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.post("/api/send")
async def send(
    photo: UploadFile = File(...),
    original: UploadFile = File(None),
    x_telegram_init_data: str = Header(""),
):
    user = validate_init_data(x_telegram_init_data, BOT_TOKEN)
    if not user:
        return JSONResponse({"ok": False, "error": "sesión de Telegram no válida"}, 401)
    uid = user["id"]
    now = time.time()
    if now - _last.get(uid, 0) < COOLDOWN:
        return JSONResponse({"ok": False, "error": "espera unos segundos"}, 429)
    _last[uid] = now
    pdata = await photo.read(MAX_PHOTO + 1)
    if not pdata or len(pdata) > MAX_PHOTO or not _kind(pdata):
        return JSONResponse({"ok": False, "error": "vista previa inválida"}, 400)
    odata = None
    if original is not None:
        odata = await original.read(MAX_ORIG + 1)
        if not odata or len(odata) > MAX_ORIG or not _kind(odata):
            return JSONResponse({"ok": False, "error": "original inválido"}, 400)
    pext, pmime = _kind(pdata)
    async with httpx.AsyncClient(timeout=120) as c:
        r = await tg_call(c, "sendPhoto", data={"chat_id": uid, "caption": "Tu montaje facial"},
                          files={"photo": (f"montaje.{pext}", pdata, pmime)})
        sent = r.status_code == 200
        doc = odata or (None if sent else pdata)
        if doc:
            dext, dmime = _kind(doc)
            r2 = await tg_call(c, "sendDocument",
                               data={"chat_id": uid, "caption": "Original sin compresión"},
                               files={"document": (f"montaje.{dext}", doc, dmime)})
            sent = sent or r2.status_code == 200
    if not sent:
        return JSONResponse({"ok": False, "error": "Telegram rechazó el envío"}, 502)
    return {"ok": True}


@app.post("/webhook/{secret}")
async def webhook(secret: str, request: Request):
    if not BOT_TOKEN or not hmac.compare_digest(secret, WEBHOOK_SECRET):
        raise HTTPException(404)

    body = await request.json()
    msg = body.get("message") or {}
    chat = (msg.get("chat") or {}).get("id")
    if not chat:
        return {"ok": True}

    _cleanup_pending()
    text = (msg.get("text") or "").strip()

    if text.startswith("/reset"):
        _pending.pop(chat, None)
        async with httpx.AsyncClient(timeout=20) as c:
            await tg_call(c, "sendMessage", json={"chat_id": chat, "text": "Listo, cola limpia."})
        return {"ok": True}

    if text.startswith("/mode"):
        slot = _pending.get(chat) or {"photo": None, "ts": time.time(), "doc_mode": SEND_DOCUMENT}
        slot["doc_mode"] = not slot.get("doc_mode", SEND_DOCUMENT)
        slot["ts"] = time.time()
        _pending[chat] = slot
        async with httpx.AsyncClient(timeout=20) as c:
            await tg_call(c, "sendMessage", json={
                "chat_id": chat,
                "text": f"Documento sin compresión: {'ON' if slot['doc_mode'] else 'OFF'}.",
            })
        return {"ok": True}

    file_id = None
    photos = msg.get("photo") or []
    if photos:
        file_id = photos[-1].get("file_id")
    elif (msg.get("document") or {}).get("mime_type", "").startswith("image/"):
        file_id = msg["document"]["file_id"]

    media_group_id = msg.get("media_group_id")
    if file_id and media_group_id:
        async with _state_lock:
            _albums.setdefault(media_group_id, []).append({"chat_id": chat, "file_id": file_id})
            if media_group_id not in _album_tasks:
                _album_tasks[media_group_id] = asyncio.create_task(_flush_album(media_group_id))
        return {"ok": True}

    if file_id:
        async with httpx.AsyncClient(timeout=120) as tc:
            img_bytes = await _download_tg_file(tc, file_id)
            if not img_bytes:
                await tg_call(tc, "sendMessage", json={"chat_id": chat, "text": "No pude descargar la imagen."})
                return {"ok": True}
            slot = _pending.get(chat)
            if not slot or not slot.get("photo"):
                doc_mode = slot.get("doc_mode", SEND_DOCUMENT) if slot else SEND_DOCUMENT
                _pending[chat] = {"photo": img_bytes, "ts": time.time(), "doc_mode": doc_mode}
                await tg_call(tc, "sendMessage", json={
                    "chat_id": chat,
                    "text": "1/2 modelo guardado. Envía 2/2 rostro.",
                })
                return {"ok": True}
            base_bytes = slot["photo"]
            doc_mode = slot.get("doc_mode", SEND_DOCUMENT)
            _pending.pop(chat, None)
            await tg_call(tc, "sendMessage", json={"chat_id": chat, "text": "Procesando montaje…"})
        asyncio.create_task(_process_pair(chat, base_bytes, img_bytes, doc_mode))
        return {"ok": True}

    async with httpx.AsyncClient(timeout=20) as tc:
        markup = (
            {"inline_keyboard": [[{"text": "Abrir editor (respaldo)", "web_app": {"url": PUBLIC_URL}}]]}
            if PUBLIC_URL else None
        )
        payload = {
            "chat_id": chat,
            "text": "Modo viaje automático: envía 2 fotos (álbum o una por una: modelo y luego rostro). Comandos: /reset · /mode",
        }
        if markup:
            payload["reply_markup"] = markup
        await tg_call(tc, "sendMessage", json=payload)
    return {"ok": True}
