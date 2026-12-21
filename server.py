"""Servidor de la mini app «Montaje facial» para Telegram.

Variables de entorno:
  BOT_TOKEN   token del bot (de @BotFather)               [obligatoria]
  PUBLIC_URL  URL pública HTTPS donde corre esto           [para configurar el bot solo]
Arranque:  uvicorn server:app --host 0.0.0.0 --port $PORT
"""
import hashlib, hmac, json, logging, os, time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qsl

import httpx
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
PUBLIC_URL = os.environ.get("PUBLIC_URL", "").rstrip("/")
TG_API = os.environ.get("TELEGRAM_API", "https://api.telegram.org")
WEBHOOK_SECRET = hashlib.sha256(("wh:" + BOT_TOKEN).encode()).hexdigest()[:32]
INDEX = Path(__file__).parent / "static" / "index.html"
MAX_PHOTO = 10 * 1024 * 1024
MAX_ORIG = 45 * 1024 * 1024
MAX_AGE = 24 * 3600          # la sesión de Telegram debe tener menos de 24 h
COOLDOWN = 3.0               # segundos mínimos entre envíos de un mismo usuario
_last = {}

log = logging.getLogger("montaje")
logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)  # evita que el token salga en los registros


def validate_init_data(init_data: str, token: str, max_age: int = MAX_AGE):
    """Valida Telegram.WebApp.initData (HMAC oficial). Devuelve el dict del usuario o None."""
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not BOT_TOKEN:
        log.warning("Falta BOT_TOKEN: el envío al chat no funcionará.")
    elif PUBLIC_URL:
        try:
            async with httpx.AsyncClient(timeout=20) as c:
                r1 = await tg_call(c, "setWebhook", json={
                    "url": f"{PUBLIC_URL}/webhook/{WEBHOOK_SECRET}", "allowed_updates": ["message"]})
                r2 = await tg_call(c, "setChatMenuButton", json={"menu_button": {
                    "type": "web_app", "text": "Montaje facial", "web_app": {"url": PUBLIC_URL}}})
                log.info("setWebhook %s · setChatMenuButton %s", r1.status_code, r2.status_code)
        except Exception as e:  # el servidor sigue aunque falle la configuración
            log.error("No se pudo configurar el bot: %s", e)
    else:
        log.warning("Falta PUBLIC_URL: configura el botón de menú a mano en @BotFather.")
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/")
async def index():
    return FileResponse(INDEX, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.get("/healthz")
async def healthz():
    return {"ok": True}


def _kind(data: bytes):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png", "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpg", "image/jpeg"
    return None


@app.post("/api/send")
async def send(photo: UploadFile = File(...), original: UploadFile = File(None),
               x_telegram_init_data: str = Header("")):
    user = validate_init_data(x_telegram_init_data, BOT_TOKEN)
    if not user:
        return JSONResponse({"ok": False, "error": "sesión de Telegram no válida, vuelve a abrir la app"}, 401)
    uid = user["id"]
    now = time.time()
    if now - _last.get(uid, 0) < COOLDOWN:
        return JSONResponse({"ok": False, "error": "espera unos segundos"}, 429)
    _last[uid] = now
    pdata = await photo.read(MAX_PHOTO + 1)
    if not pdata or len(pdata) > MAX_PHOTO or not _kind(pdata):
        return JSONResponse({"ok": False, "error": "vista previa vacía, grande o con formato no válido"}, 400)
    odata = None
    if original is not None:
        odata = await original.read(MAX_ORIG + 1)
        if not odata or len(odata) > MAX_ORIG or not _kind(odata):
            return JSONResponse({"ok": False, "error": "original vacío, grande o con formato no válido"}, 400)
    pext, pmime = _kind(pdata)
    async with httpx.AsyncClient(timeout=120) as c:
        try:
            r = await tg_call(c, "sendPhoto", data={"chat_id": uid, "caption": "Tu montaje facial"},
                              files={"photo": (f"montaje.{pext}", pdata, pmime)})
            sent = r.status_code == 200
            doc = odata or (None if sent else pdata)
            if doc:
                dext, dmime = _kind(doc)
                r2 = await tg_call(c, "sendDocument",
                                   data={"chat_id": uid, "caption": "Original en alta resolución, sin compresión"},
                                   files={"document": (f"montaje.{dext}", doc, dmime)})
                sent = sent or r2.status_code == 200
                r = r if r.status_code != 200 else r2
        except httpx.HTTPError as e:
            log.error("Telegram no respondió: %s", e)
            return JSONResponse({"ok": False, "error": "Telegram no respondió"}, 502)
    if not sent:
        log.error("Telegram rechazó la imagen: %s", r.text[:300])
        return JSONResponse({"ok": False, "error": "Telegram rechazó la imagen (¿iniciaste el bot con /start?)"}, 502)
    return {"ok": True}


@app.post("/webhook/{secret}")
async def webhook(secret: str, request: Request):
    if not BOT_TOKEN or not hmac.compare_digest(secret, WEBHOOK_SECRET):
        raise HTTPException(404)
    msg = (await request.json()).get("message") or {}
    chat = (msg.get("chat") or {}).get("id")
    if chat and PUBLIC_URL:
        async with httpx.AsyncClient(timeout=20) as c:
            await tg_call(c, "sendMessage", json={
                "chat_id": chat,
                "text": "Pulsa el botón para abrir el montaje facial. Subes la foto del modelo y la del rostro, y todo se ajusta solo.",
                "reply_markup": {"inline_keyboard": [[{"text": "Abrir montaje facial", "web_app": {"url": PUBLIC_URL}}]]}})
    return {"ok": True}
