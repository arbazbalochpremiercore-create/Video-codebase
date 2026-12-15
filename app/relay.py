"""Front door of the app pod (port 8787).

- /agent ...........  public voice-agent page (talking avatar) + its static files and avatar image
- /agent/ws ........  WebSocket bridge to the Unmute serverless endpoint on RunPod. Adds the RunPod API key and the
                      agent's instructions/voice server-side, so visitors can neither see the key nor change the prompt.
- everything else ..  proxied to the Flowstage studio (server.py on 127.0.0.1:8788), login handled there.
"""
import asyncio
import json
import os
import time
from pathlib import Path

import aiohttp
from aiohttp import web

PORT = int(os.environ.get("PORT", "8787"))
STUDIO = os.environ.get("STUDIO_URL", "http://127.0.0.1:8788")
DATA = Path(os.environ.get("DATA_DIR", Path(__file__).parent / "data"))
AGENT_DIR = DATA / "agent"
STATIC = Path(__file__).parent / "static" / "agent"
AGENT_ENDPOINT = os.environ.get("AGENT_ENDPOINT_ID", "")
RUNPOD_KEY = os.environ.get("RUNPOD_API_KEY", "")
MAX_CALLS = int(os.environ.get("AGENT_MAX_CALLS", "3"))
MAX_CALL_S = int(os.environ.get("AGENT_MAX_CALL_SECONDS", "600"))
WAKE_TIMEOUT_S = 420
SILENCE_HANGUP_S = int(os.environ.get("AGENT_SILENCE_HANGUP_SECONDS", "120"))

DEFAULTS = {
    "name": "Ava",
    "title": "Your AI assistant",
    "voice": "unmute-prod-website/p329_022.wav",
    "instructions": "You are a friendly, concise voice assistant for our company. Greet the caller, ask how you can help, "
                    "and keep every answer short and conversational.",
}
VOICES = json.loads((STATIC / "voices.json").read_text())
VOICE_IDS = {v["id"] for v in VOICES}
active_calls = 0
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding",
       "upgrade", "content-length", "content-encoding", "host"}


def settings():
    try:
        return {**DEFAULTS, **json.loads((AGENT_DIR / "settings.json").read_text())}
    except Exception:
        return dict(DEFAULTS)


def avatar_file():
    for f in sorted(AGENT_DIR.glob("avatar.*")) if AGENT_DIR.exists() else []:
        return f
    return None


def upstream(path):
    return f"https://{AGENT_ENDPOINT}.api.runpod.ai{path}"


# ------------------------------------------------------------------ public agent routes
async def agent_page(_):
    return web.FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


async def agent_static(req):
    name = req.match_info["name"]
    f = (STATIC / name).resolve()
    if STATIC.resolve() not in f.parents or not f.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(f, headers={"Cache-Control": "public, max-age=3600"})


async def agent_info(_):
    s = settings()
    a = avatar_file()
    return web.json_response({"name": s["name"], "title": s["title"], "configured": bool(AGENT_ENDPOINT), "voice": s["voice"],
                              "voices": [{**v, "preview": "https://huggingface.co/kyutai/tts-voices/resolve/main/" + v["id"]}
                                         for v in VOICES],
                              "avatar": f"/agent/avatar?v={int(a.stat().st_mtime)}" if a else None,
                              "busy": active_calls >= MAX_CALLS})


async def agent_avatar(_):
    a = avatar_file()
    if not a:
        raise web.HTTPNotFound()
    return web.FileResponse(a, headers={"Cache-Control": "public, max-age=300"})


async def wait_ready(http, send_status, gone):
    """Poll the endpoint until a worker is healthy. Requests also make RunPod start a worker if none is running."""
    t0 = time.time()
    while time.time() - t0 < WAKE_TIMEOUT_S:
        if gone():  # caller left while waiting: stop poking RunPod so it can scale back to zero
            return False
        try:
            async with http.get(upstream("/ping"), timeout=aiohttp.ClientTimeout(total=25)) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        await send_status("waking", int(time.time() - t0))
        await asyncio.sleep(3)
    return False


async def agent_ws(req):
    global active_calls
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=8 * 1024 * 1024)
    await ws.prepare(req)

    async def status(state, waited=0, msg=""):
        if not ws.closed:
            await ws.send_json({"type": "agent.status", "status": state, "waited": waited, "message": msg})

    if not AGENT_ENDPOINT or not RUNPOD_KEY:
        await status("error", msg="The voice agent is not configured yet.")
        await ws.close()
        return ws
    if active_calls >= MAX_CALLS:
        await status("error", msg="All lines are busy. Please try again in a minute.")
        await ws.close()
        return ws

    active_calls += 1
    s = settings()
    if req.query.get("voice") in VOICE_IDS:  # visitor picked a voice on the page
        s["voice"] = req.query["voice"]
    headers = {"Authorization": f"Bearer {RUNPOD_KEY}"}
    try:
        async with aiohttp.ClientSession(headers=headers) as http:
            await status("connecting")
            def gone():
                t = req.transport
                return ws.closed or t is None or t.is_closing()
            if not await wait_ready(http, status, gone):
                if gone():
                    return ws
                await status("error", msg="The agent did not wake up in time. Please try again.")
                return ws
            try:
                up = await http.ws_connect(upstream("/v1/realtime").replace("https://", "wss://"),
                                           protocols=("realtime",), heartbeat=20, max_msg_size=8 * 1024 * 1024,
                                           timeout=aiohttp.ClientWSTimeout(ws_receive=None, ws_close=10))
            except Exception as e:
                await status("error", msg=f"Could not reach the agent ({type(e).__name__}). Please try again.")
                return ws
            await up.send_json({"type": "session.update", "session": {
                "instructions": {"type": "constant", "text": s["instructions"]},
                "voice": s["voice"], "allow_recording": False}})
            await status("live")
            stats = {"mic_chunks": 0, "audio_out": 0, "user_words": 0, "agent_words": 0, "errors": []}
            t_live = time.time()
            last_speech = [time.time()]

            async def client_to_up():
                async for m in ws:
                    if m.type != aiohttp.WSMsgType.TEXT:
                        break
                    try:
                        kind = json.loads(m.data).get("type")
                    except Exception:
                        continue
                    if kind == "input_audio_buffer.append":  # visitors may only send audio
                        stats["mic_chunks"] += 1
                        await up.send_str(m.data)

            async def up_to_client():
                async for m in up:
                    if m.type != aiohttp.WSMsgType.TEXT:
                        break
                    try:
                        ev = json.loads(m.data)
                        k = ev.get("type")
                        if k == "response.audio.delta":
                            stats["audio_out"] += 1
                        elif k == "response.text.delta":
                            stats["agent_words"] += 1
                        elif k == "conversation.item.input_audio_transcription.delta":
                            stats["user_words"] += 1
                            last_speech[0] = time.time()
                        elif k == "input_audio_buffer.speech_started":
                            last_speech[0] = time.time()
                        elif k == "error":
                            stats["errors"].append(str(ev.get("error", {}).get("message", ""))[:120])
                    except Exception:
                        pass
                    await ws.send_str(m.data)

            async def silence_watch():  # hang up when the caller has said nothing for SILENCE_HANGUP_S
                while time.time() - last_speech[0] < SILENCE_HANGUP_S:
                    await asyncio.sleep(5)
                stats["hangup"] = "silence"

            tasks = [asyncio.create_task(client_to_up()), asyncio.create_task(up_to_client()),
                     asyncio.create_task(silence_watch())]
            done, pending = await asyncio.wait(tasks, timeout=MAX_CALL_S, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            if not done:
                await status("ended", msg="Call time limit reached.")
            elif stats.get("hangup") == "silence":
                await status("ended", msg="Call ended after 2 minutes of silence.")
            await up.close()
            print(f"[agent] call ended after {int(time.time() - t_live)}s: {json.dumps(stats)}", flush=True)
    finally:
        active_calls -= 1
        if not ws.closed:
            await ws.close()
    return ws


# ------------------------------------------------------------------ studio proxy
async def proxy(req):
    if req.headers.get("Upgrade", "").lower() == "websocket":
        raise web.HTTPNotFound()
    headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
    headers["X-Forwarded-Proto"] = req.headers.get("X-Forwarded-Proto", "https")
    body = await req.read() if req.can_read_body else None
    http = req.app["http"]
    async with http.request(req.method, STUDIO + req.rel_url.raw_path_qs, headers=headers, data=body,
                            allow_redirects=False) as r:
        out = web.StreamResponse(status=r.status, reason=r.reason)
        for k, v in r.headers.items():
            if k.lower() not in HOP:
                out.headers.add(k, v)
        if r.headers.get("Content-Length") and "Content-Encoding" not in r.headers:
            out.content_length = int(r.headers["Content-Length"])
        await out.prepare(req)
        async for chunk in r.content.iter_chunked(256 * 1024):
            await out.write(chunk)
        await out.write_eof()
        return out


async def on_start(app):
    app["http"] = aiohttp.ClientSession(auto_decompress=False, timeout=aiohttp.ClientTimeout(total=None, sock_read=600))


async def on_stop(app):
    await app["http"].close()


def main():
    app = web.Application(client_max_size=40 * 1024 * 1024)
    app.router.add_get("/agent", agent_page)
    app.router.add_get("/agent/", agent_page)
    app.router.add_get("/agent/info", agent_info)
    app.router.add_get("/agent/avatar", agent_avatar)
    app.router.add_get("/agent/ws", agent_ws)
    app.router.add_get("/agent/static/{name}", agent_static)
    app.router.add_route("*", "/{tail:.*}", proxy)
    app.on_startup.append(on_start)
    app.on_cleanup.append(on_stop)
    print(f"relay on :{PORT} -> studio {STUDIO}; agent endpoint {AGENT_ENDPOINT or '(not set)'}", flush=True)
    web.run_app(app, host="0.0.0.0", port=PORT, access_log=None)


if __name__ == "__main__":
    main()
