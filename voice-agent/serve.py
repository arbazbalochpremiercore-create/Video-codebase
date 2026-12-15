"""Unmute backend + /ping health route for a RunPod load-balancing serverless worker."""
import logging
import os

import httpx
import uvicorn
from fastapi import Response

from unmute.main_websocket import app  # noqa: E402  (the official Unmute FastAPI app: /v1/realtime, /v1/health, ...)


logging.getLogger("httpx").setLevel(logging.WARNING)


@app.get("/ping")
async def ping():
    # RunPod routes traffic only when this returns 200; 204 means "still starting".
    try:
        async with httpx.AsyncClient(timeout=2) as c:
            for port in (8090, 8089):  # STT, TTS
                (await c.get(f"http://127.0.0.1:{port}/api/build_info")).raise_for_status()
        return {"status": "healthy"}
    except Exception:
        return Response(status_code=204)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "80")), ws_per_message_deflate=False,
                ws_ping_interval=20, ws_ping_timeout=30)
