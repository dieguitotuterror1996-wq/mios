# Montaje facial · mini app de Telegram

El usuario abre el bot, sube la foto del **modelo** y la del **rostro**, y el montaje se hace solo
(pose, mirada, frente, cabello, color). Con un toque en **«Enviar al chat»** recibe el resultado en Telegram
(foto + archivo original sin compresión).

El procesamiento ocurre **en el teléfono del usuario**. Al servidor solo llega la imagen final, que reenvía
a Telegram y no guarda.

## Puesta en marcha (≈10 minutos)

1. **Crear el bot**: en Telegram abre @BotFather → `/newbot` → copia el **token**.
2. **Publicar el servidor** (necesita una URL **HTTPS** pública). En Render, Railway, Fly.io o similar:
   - Sube esta carpeta.
   - Instalar: `pip install -r requirements.txt`
   - Arrancar: `uvicorn server:app --host 0.0.0.0 --port $PORT`
   - Variables de entorno:
     - `BOT_TOKEN` = el token de BotFather
     - `PUBLIC_URL` = la URL pública (ej. `https://montaje.onrender.com`, sin `/` al final)
3. Al arrancar, el servidor **configura solo** el webhook y el botón de menú del bot.
4. En Telegram, abre tu bot y envía `/start`. Verás el botón **Abrir montaje facial**.

### Probar en tu computadora
```
pip install -r requirements.txt
BOT_TOKEN=123:ABC PUBLIC_URL=https://TU-TUNEL uvicorn server:app --port 8000
```
Usa un túnel HTTPS (`cloudflared tunnel --url http://localhost:8000` o `ngrok http 8000`) y pon esa URL en `PUBLIC_URL`.

## Notas
- Cada usuario debe haber iniciado el bot con `/start` una vez; si no, Telegram no deja que el bot le escriba.
- La primera carga necesita internet (el motor de detección de rostros se descarga de jsDelivr/Google).
- Las fotos del teléfono se reducen a 2560 px por lado para no agotar la memoria.
- Seguridad: el servidor valida la firma oficial de Telegram (`initData`) en cada envío, rechaza sesiones de más
  de 24 h y limita a un envío cada 3 s por usuario.
- Si Telegram rechaza la foto (dimensiones), el servidor la manda como archivo.
- Fuera de Telegram, `index.html` funciona como página normal y muestra el botón **Descargar**.
