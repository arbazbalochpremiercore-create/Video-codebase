#!/usr/bin/env python3
"""Flowstage - local studio app for the HyperFlow H3 Flash RunPod endpoint.

Pure standard library: no pip installs needed.
  python3 app/server.py          ->  http://127.0.0.1:8787

The RunPod key stays here on the backend (read from ../.env); the browser never sees it.
"""

import base64
import hashlib
import hmac
import json
import mimetypes
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data"))
VIDEOS = DATA / "videos"
JOBS_FILE = DATA / "jobs.json"
VOICES = DATA / "voices"
PRESET_DIR = Path(__file__).resolve().parent / "voices"
APP_SOURCE = os.environ.get("APP_SOURCE", "")  # raw GitHub base of app/, used to fetch preset voices on the pod
AUDIO_EXT = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/mpeg": "mp3", "audio/mp3": "mp3",
             "audio/mp4": "m4a", "audio/x-m4a": "m4a", "audio/aac": "aac", "audio/ogg": "ogg", "audio/flac": "flac",
             "audio/x-flac": "flac", "audio/webm": "webm"}
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8787"))
MAX_BODY = 60 * 1024 * 1024
POLL_EVERY = 5
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
SESSION_DAYS = 30

LOGIN_PAGE = b"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Flowstage - sign in</title><style>body{margin:0;height:100vh;display:grid;place-items:center;background:#0b0b0e;color:#ececf1;
font:15px system-ui,sans-serif}form{background:#131318;border:1px solid #26262f;border-radius:16px;padding:28px;width:300px;display:grid;gap:14px}
input{background:#1a1a21;border:1px solid #26262f;border-radius:10px;padding:11px;color:inherit;font:inherit}
button{background:#c6f24e;color:#141a00;border:0;border-radius:10px;padding:12px;font-weight:700;cursor:pointer}
small{color:#ff6b6b;min-height:1em}</style></head><body><form method="post" action="/login"><b>Flowstage</b>
<input type="password" name="password" placeholder="Password" autofocus required><button>Sign in</button><small>__ERR__</small>
<span style="color:#8b8b99;font-size:12px">Powered by MiniMax H3 (HyperFlow H3 Flash)</span></form></body></html>"""


def _sign(expiry: int) -> str:
    mac = hmac.new(APP_PASSWORD.encode(), str(expiry).encode(), hashlib.sha256).hexdigest()
    return f"{expiry}.{mac}"


def _valid_session(cookie_header: str) -> bool:
    if not APP_PASSWORD:
        return True
    for part in (cookie_header or "").split(";"):
        k, _, v = part.strip().partition("=")
        if k == "fs_session" and "." in v:
            exp, _, _mac = v.partition(".")
            if exp.isdigit() and int(exp) > time.time() and hmac.compare_digest(_sign(int(exp)), v):
                return True
    return False
DONE = ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT", "ERROR")

ASPECTS = {"16:9": (1344, 768), "9:16": (768, 1344), "1:1": (1024, 1024)}

_lock = threading.Lock()
_jobs = {}


# ---------------------------------------------------------------- config / storage
def env():
    vals = {}
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip().strip("'\"")
    for k in ("RUNPOD_API_KEY", "RUNPOD_ENDPOINT_ID", "LLM_API_KEY"):
        if os.environ.get(k):
            vals[k] = os.environ[k]
    return vals


def save_jobs():
    DATA.mkdir(exist_ok=True)
    tmp = JOBS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(list(_jobs.values()), indent=1))
    tmp.replace(JOBS_FILE)


def load_jobs():
    if JOBS_FILE.exists():
        for j in json.loads(JOBS_FILE.read_text()):
            _jobs[j["id"]] = j


# ---------------------------------------------------------------- prompt enhancer (LLM)
LLM_BASE = os.environ.get("LLM_BASE", "https://ollama.com")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-v4.1-flash")
GUIDE_URL = "https://huggingface.co/MiniMaxAI/MiniMax-H3/raw/main/docs/VIDEO_PROMPT_WRITING_GUIDE_{}_en.md"
_guides = {}


def guide(kind):
    """MiniMax's official prompt-writing guides (base: T2VA/I2VA/FL2VA, ref: full-reference). Cached on disk."""
    if kind not in _guides:
        f = DATA / "prompting" / f"guide_{kind}.md"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(GUIDE_URL.format(kind), f)
        _guides[kind] = f.read_text()
    return _guides[kind]


SYSTEM_RULES = """You rewrite a user's short video idea into the exact prompt format the MiniMax-H3 video+audio model was trained on.
Follow the guide below precisely: section names, order, labels, the <d>[Language] ...</d> dialogue markup, timestamps, camera
wording and sound sections. Output ONLY the final prompt text, with no preamble, no markdown fences and no commentary.

Hard rules:
- Keep everything the user asked for (people, actions, dialogue words, setting, mood, camera). Never drop or change their dialogue lines.
- Make it concrete and visual, but do not invent identity details of referenced people that the user did not give; refer to them by their
  labels (<Picture N>, <Subject N>, <Audio N>) and describe only what is safe to infer (clothing/appearance only if the user mentioned it).
- Fit the action to the target duration; one shot unless the user asks for cuts. Write in English except dialogue (keep its language).
- If voices (<Audio N>) are provided, define each as the voice timbre reference for the matching speaker and make that speaker's lines use it.
- No unsafe, sexual, or real-public-figure impersonation content; if asked, rewrite neutrally.
"""


PLAYBOOK = DATA / "prompting" / "playbook.md"

ADAPT = """You are the prompt writer inside an internal video studio. The video model is HyperFlow H3 (MiniMax-H3), not Seedance/Higgsfield:
read every mention of Seedance/Higgsfield in the playbook as this model. Follow the team PLAYBOOK below for how to write the video prompt
(template, timed TIMELINE beats that add up exactly to the clip length, STARTS/ENDS, CHARACTERS, CAMERA, AUDIO, restated details,
screen direction, word limits, negatives).

Output rules for this tool (they override the playbook's "output format" section):
- Output ONLY the single video prompt text, ready to paste: no script, no timing table, no notes, no captions, no settings,
  no questions, no markdown and no code fences.
- Reference images are labelled <Picture 1>, <Picture 2>... Wherever the playbook says "from the reference image", write
  "from <Picture N>" with the right number. Never describe a face in a new way.
- Voices are labelled <Audio 1>, <Audio 2>... When voices are given, state in CHARACTERS which character speaks with which
  "voice timbre from <Audio N>", and in the TIMELINE write each spoken line as <d>[English] exact line</d> (keep the line's
  own language tag if it is not English), still with the speaker, energy, tone and accent.
- Keep the user's exact dialogue lines; fix only spelling. Use the given duration and aspect ratio.
"""


def enhance_prompt(req):
    mode = req.get("mode", "t2va")
    idea = (req.get("prompt") or "").strip()
    if not idea:
        raise ValueError("Write your idea first, then enhance it")
    key = env().get("LLM_API_KEY")
    if not key:
        raise RuntimeError("Set LLM_API_KEY to use Enhance")
    frames = int(req.get("frames", 124))
    secs = round(frames / 24, 2)
    ctx = [f"Target duration: {secs} seconds at 24 fps.", f"Aspect ratio: {req.get('aspect') or '16:9'}."]
    if mode == "ref2va":
        n = max(1, int(req.get("n_images") or 1))
        ctx.append(f"Task: full-reference mode. Reference images provided: " + ", ".join(f"<Picture {i+1}>" for i in range(n)) + ".")
        for j, vid in enumerate((req.get("voices") or [])[:3]):
            v = find_voice(vid)
            if v:
                desc = ", ".join(x for x in (v.get("gender"), v.get("accent"), v.get("tone")) if x)
                ctx.append(f"<Audio {j+1}> is a spoken voice sample ({desc}) to use as a voice timbre reference.")
        g = guide("ref")
    elif mode == "fl2va":
        if req.get("has_last_image"):
            ctx.append(f"Task: FL2VA. <Picture 1> is the first frame (0.00 s) and <Picture 2> the last frame ({secs:.2f} s).")
        else:
            ctx.append("Task: I2VA. <Picture 1> is the first frame of the video.")
        g = guide("base")
    else:
        ctx.append("Task: T2VA (text only, no reference images).")
        g = guide("base")
    body = {
        "model": LLM_MODEL,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.5},
        "messages": [
            {"role": "system", "content": (ADAPT + "\n\n===== PLAYBOOK =====\n" + PLAYBOOK.read_text()) if PLAYBOOK.exists()
             else SYSTEM_RULES + "\n\n===== GUIDE =====\n" + g},
            {"role": "user", "content": "\n".join(ctx) + "\n\nUser's idea:\n" + idea},
        ],
    }
    r = urllib.request.Request(f"{LLM_BASE}/api/chat", data=json.dumps(body).encode(), method="POST",
                               headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=180) as resp:
            out = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"LLM error {e.code}: {e.read()[:200].decode(errors='replace')}")
    text = (out.get("message") or {}).get("content", "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    if not text:
        raise RuntimeError("The LLM returned an empty prompt; try again")
    return {"prompt": text, "model": LLM_MODEL,
            "tokens": [out.get("prompt_eval_count"), out.get("eval_count")]}


# ---------------------------------------------------------------- voices
_presets = {"credit": "", "voices": []}


def load_presets():
    """Preset voices ship with the app (app/voices). On the pod only server.py is fetched, so download them once."""
    global _presets
    src = PRESET_DIR
    if not (src / "index.json").exists() and APP_SOURCE:
        src = DATA / "voice-presets"
        src.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(f"{APP_SOURCE}/voices/index.json", src / "index.json")
            for v in json.loads((src / "index.json").read_text())["voices"]:
                if not (src / v["file"]).exists():
                    urllib.request.urlretrieve(f"{APP_SOURCE}/voices/{v['file']}", src / v["file"])
        except Exception as e:
            print(f"[voices] could not fetch presets: {e}")
    if (src / "index.json").exists():
        _presets = json.loads((src / "index.json").read_text())
        for v in _presets["voices"]:
            v["path"] = str(src / v["file"])
            v["preset"] = True
    print(f"[voices] {len(_presets['voices'])} preset voices")


def user_voices():
    f = VOICES / "user.json"
    return json.loads(f.read_text()) if f.exists() else []


def save_user_voices(vs):
    VOICES.mkdir(parents=True, exist_ok=True)
    (VOICES / "user.json").write_text(json.dumps(vs, indent=1))


def all_voices():
    return _presets["voices"] + user_voices()


def find_voice(vid):
    return next((v for v in all_voices() if v["id"] == vid), None)


def public_voice(v):
    keep = ("id", "name", "gender", "accent", "tone", "seconds", "preset", "transcript")
    return {**{k: v.get(k) for k in keep}, "url": f"/voice-audio/{v['id']}"}


def add_user_voice(req):
    name = (req.get("name") or "").strip()[:40] or "My voice"
    data = req.get("data") or ""
    m = re.match(r"data:([^;,]+)?(;base64)?,(.*)", data, re.S)
    if not m:
        raise ValueError("Upload an audio file")
    ext = AUDIO_EXT.get((m.group(1) or "").lower())
    if not ext:
        raise ValueError(f"Unsupported audio type {m.group(1)}; use WAV, MP3, M4A, OGG or FLAC")
    raw = base64.b64decode(m.group(3))
    if len(raw) > 15 * 1024 * 1024:
        raise ValueError("Voice file too large (15 MB max); 5-20 seconds of clear speech is ideal")
    vid = "u" + uuid.uuid4().hex[:10]
    VOICES.mkdir(parents=True, exist_ok=True)
    (VOICES / f"{vid}.{ext}").write_bytes(raw)
    v = {"id": vid, "name": name, "gender": req.get("gender") or "", "accent": "", "tone": "your upload",
         "file": f"{vid}.{ext}", "path": str(VOICES / f"{vid}.{ext}"), "preset": False}
    save_user_voices(user_voices() + [v])
    return v


# ---------------------------------------------------------------- voice agent settings (public page is served by relay.py)
AGENT_DIR = DATA / "agent"
AGENT_DEFAULTS = {
    "name": "Ava",
    "title": "Your AI assistant",
    "voice": "unmute-prod-website/p329_022.wav",
    "instructions": "You are a friendly, concise voice assistant for our company. Greet the caller, ask how you can help, "
                    "and keep every answer short and conversational.",
}
# Kyutai TTS voices that the worker loads (kyutai/tts-voices, unmute-prod-website/**).
AGENT_VOICES = [  # only voices licensed for commercial use (CC BY 4.0 / CC BY 3.0 / CC0); preview via Hugging Face
    {"id": "unmute-prod-website/p329_022.wav", "name": "Olivia", "desc": "Female · American · friendly", "group": "English"},
    {"id": "unmute-prod-website/developer-1.mp3", "name": "Dev", "desc": "Male · upbeat, casual", "group": "English"},
    {"id": "unmute-prod-website/default_voice.wav", "name": "Sam", "desc": "Neutral · clear", "group": "English"},
    {"id": "unmute-prod-website/freesound/440565_why-is-there-educationwav.mp3", "name": "Gertrude", "desc": "Female · warm, older", "group": "English"},
    {"id": "unmute-prod-website/freesound/519189_request-42---hmm-i-dont-knowwav.mp3", "name": "Oscar", "desc": "Male · British · dry", "group": "English"},
    {"id": "alba-mackenna/casual.wav", "name": "Alba (casual)", "desc": "Female · Scottish · relaxed", "group": "English"},
    {"id": "alba-mackenna/merchant.wav", "name": "Alba (merchant)", "desc": "Female · lively, salesy", "group": "English"},
    {"id": "alba-mackenna/announcer.wav", "name": "Alba (announcer)", "desc": "Female · energetic announcer", "group": "English"},
    {"id": "alba-mackenna/a-moment-by.wav", "name": "Alba (calm)", "desc": "Female · soft, calm", "group": "English"},
    {"id": "vctk/p225_023.wav", "name": "Emma", "desc": "Female · English (South)", "group": "British & Irish"},
    {"id": "vctk/p226_023.wav", "name": "Henry", "desc": "Male · English (Surrey)", "group": "British & Irish"},
    {"id": "vctk/p227_023.wav", "name": "Arthur", "desc": "Male · English (Cumbria)", "group": "British & Irish"},
    {"id": "vctk/p228_023.wav", "name": "Sophie", "desc": "Female · English (South)", "group": "British & Irish"},
    {"id": "vctk/p229_023.wav", "name": "Lucy", "desc": "Female · English (South)", "group": "British & Irish"},
    {"id": "vctk/p230_023.wav", "name": "Hannah", "desc": "Female · English (Stockton)", "group": "British & Irish"},
    {"id": "vctk/p231_023.wav", "name": "Chloe", "desc": "Female · English (South)", "group": "British & Irish"},
    {"id": "vctk/p232_023.wav", "name": "George", "desc": "Male · English (South)", "group": "British & Irish"},
    {"id": "vctk/p233_023.wav", "name": "Megan", "desc": "Female · English (Staffordshire)", "group": "British & Irish"},
    {"id": "vctk/p234_023.wav", "name": "Isla", "desc": "Female · Scottish", "group": "British & Irish"},
    {"id": "vctk/p236_023.wav", "name": "Holly", "desc": "Female · English (Manchester)", "group": "British & Irish"},
    {"id": "vctk/p237_023.wav", "name": "Callum", "desc": "Male · Scottish", "group": "British & Irish"},
    {"id": "vctk/p238_023.wav", "name": "Niamh", "desc": "Female · Northern Irish", "group": "British & Irish"},
    {"id": "vctk/p239_023.wav", "name": "Amelia", "desc": "Female · English (South-West)", "group": "British & Irish"},
    {"id": "vctk/p240_023.wav", "name": "Rose", "desc": "Female · English (South)", "group": "British & Irish"},
    {"id": "vctk/p241_023.wav", "name": "Fraser", "desc": "Male · Scottish", "group": "British & Irish"},
    {"id": "unmute-prod-website/developpeuse-3.wav", "name": "Camille", "desc": "Female · French", "group": "French"},
    {"id": "unmute-prod-website/fabieng-enhanced-v2.wav", "name": "Fabien", "desc": "Male · French", "group": "French"},
]
IMAGE_EXT = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/webp": "webp", "image/gif": "gif"}


def agent_settings():
    try:
        return {**AGENT_DEFAULTS, **json.loads((AGENT_DIR / "settings.json").read_text())}
    except Exception:
        return dict(AGENT_DEFAULTS)


def agent_state():
    av = next(iter(sorted(AGENT_DIR.glob("avatar.*"))), None) if AGENT_DIR.exists() else None
    return {**agent_settings(), "voices": [
                {**v, "preview": "https://huggingface.co/kyutai/tts-voices/resolve/main/" + urllib.parse.quote(v["id"])}
                for v in AGENT_VOICES],
            "avatar": f"/agent/avatar?v={int(av.stat().st_mtime)}" if av else None,
            "endpoint": bool(os.environ.get("AGENT_ENDPOINT_ID")), "page": "/agent"}


def save_agent(req):
    cur = agent_settings()
    for k, lim in (("name", 40), ("title", 80), ("instructions", 4000)):
        if k in req:
            cur[k] = str(req[k]).strip()[:lim] or AGENT_DEFAULTS[k]
    if "voice" in req:
        if req["voice"] not in {v["id"] for v in AGENT_VOICES}:
            raise ValueError("Unknown voice")
        cur["voice"] = req["voice"]
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    (AGENT_DIR / "settings.json").write_text(json.dumps(cur, indent=1))
    if "avatar" in req and req["avatar"]:
        m = re.match(r"data:([^;,]+)?(;base64)?,(.*)", req["avatar"], re.S)
        ext = m and IMAGE_EXT.get((m.group(1) or "").lower())
        if not ext:
            raise ValueError("Avatar must be a PNG, JPG, WebP or GIF image")
        raw = base64.b64decode(m.group(3))
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("Avatar too large (8 MB max)")
        for f in AGENT_DIR.glob("avatar.*"):
            f.unlink()
        (AGENT_DIR / f"avatar.{ext}").write_bytes(raw)
    return agent_state()


# ---------------------------------------------------------------- RunPod
def runpod(method, path, body=None):
    cfg = env()
    key, ep = cfg.get("RUNPOD_API_KEY"), cfg.get("RUNPOD_ENDPOINT_ID")
    if not key or not ep:
        raise RuntimeError("Set RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID in .env")
    req = urllib.request.Request(
        f"https://api.runpod.ai/v2/{ep}/{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"RunPod HTTP {e.code}: {e.read()[:300].decode(errors='replace')}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Cannot reach RunPod: {e.reason}")


def strip_data_url(s):
    return s.split(",", 1)[1] if s and s.startswith("data:") else s


def build_input(req):
    mode = req.get("mode", "t2va")
    prompt = (req.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Write a prompt first")
    inp = {
        "task": mode,
        "prompt": prompt,
        "num_frames": int(req.get("frames", 124)),
        "steps": int(req.get("steps", 6)),
    }
    if req.get("seed") not in (None, ""):
        inp["seed"] = int(req["seed"])
    if req.get("voices") and mode != "ref2va":
        raise ValueError("Voices work in References mode: add a picture of who speaks, then pick voices")
    if mode in ("t2va", "ref2va"):
        w, h = ASPECTS.get(req.get("aspect"), ASPECTS["16:9"])
        inp["width"], inp["height"] = w, h
    if mode == "t2va":
        pass
    elif mode == "fl2va":
        if not req.get("image"):
            raise ValueError("Add a first-frame image")
        inp["image"] = strip_data_url(req["image"])
        if req.get("last_image"):
            inp["last_image"] = strip_data_url(req["last_image"])
    elif mode == "ref2va":
        refs = req.get("references") or []
        if not refs:
            raise ValueError("Add at least one reference image (voices need a picture too)")
        inp["references"] = [{"type": "image", "data": strip_data_url(r)} for r in refs[:9]]
        names = []
        for vid in (req.get("voices") or [])[:3]:
            v = find_voice(vid)
            if not v:
                raise ValueError(f"Unknown voice {vid}")
            inp["references"].append({"type": "audio", "ext": Path(v["path"]).suffix.lstrip("."),
                                      "data": base64.b64encode(Path(v["path"]).read_bytes()).decode()})
            names.append(v["name"])
        inp["_voice_names"] = names
    else:
        raise ValueError(f"Unknown mode {mode}")
    return inp


def submit(req):
    inp = build_input(req)
    voice_names = inp.pop("_voice_names", [])
    res = runpod("POST", "run", {"input": inp})
    job = {
        "id": uuid.uuid4().hex[:12],
        "runpod_id": res["id"],
        "status": res.get("status", "IN_QUEUE"),
        "mode": inp["task"],
        "prompt": inp["prompt"],
        "frames": inp["num_frames"],
        "steps": inp["steps"],
        "seed": inp.get("seed"),
        "aspect": req.get("aspect") if inp["task"] in ("t2va", "ref2va") else None,
        "voices": voice_names,
        "created": time.time(),
        "finished": None,
        "video": None,
        "error": None,
    }
    with _lock:
        _jobs[job["id"]] = job
        save_jobs()
    return job


def finish(job, st):
    status = st.get("status")
    out = st.get("output") or {}
    if status == "COMPLETED" and isinstance(out, dict) and "error" in out:
        status, job["error"] = "FAILED", out["error"]
    elif status == "COMPLETED":
        VIDEOS.mkdir(parents=True, exist_ok=True)
        name = f"{job['id']}.mp4"
        if out.get("video_base64"):
            (VIDEOS / name).write_bytes(base64.b64decode(out["video_base64"]))
        elif out.get("video_url"):
            urllib.request.urlretrieve(out["video_url"], VIDEOS / name)
        job["video"] = f"/videos/{name}"
        job["seed"] = out.get("seed", job["seed"])
        job["gen_time"] = out.get("generation_time_s")
    else:
        job["error"] = job["error"] or st.get("error") or status
    job["status"] = status
    job["finished"] = time.time()


def poller():
    while True:
        time.sleep(POLL_EVERY)
        with _lock:
            pending = [j for j in _jobs.values() if j["status"] not in DONE]
        for job in pending:
            try:
                st = runpod("GET", f"status/{job['runpod_id']}")
            except Exception as e:  # network blip: keep trying
                job["warning"] = str(e)
                continue
            with _lock:
                job.pop("warning", None)
                if st.get("status") in DONE:
                    try:
                        finish(job, st)
                    except Exception as e:
                        job["status"], job["error"] = "ERROR", f"saving video failed: {e}"
                else:
                    job["status"] = st.get("status", job["status"])
                save_jobs()


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "Flowstage/1.0"

    def log_message(self, fmt, *args):
        if not self.path.startswith("/api/jobs"):
            super().log_message(fmt, *args)

    def send_json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path: Path):
        if not path.is_file():
            return self.send_json({"error": "not found"}, 404)
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        start, end = 0, size - 1
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else end
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def login_page(self, err=""):
        data = LOGIN_PAGE.replace(b"__ERR__", err.encode())
        self.send_response(401 if err else 200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authed(self):
        if _valid_session(self.headers.get("Cookie", "")):
            return True
        if self.path.startswith("/api/"):
            self.send_json({"error": "not signed in"}, 401)
        else:
            self.login_page()
        return False

    def do_GET(self):
        p = self.path.split("?", 1)[0]
        if p == "/logout":
            self.send_response(302)
            self.send_header("Set-Cookie", "fs_session=; Path=/; Max-Age=0")
            self.send_header("Location", "/")
            self.end_headers()
            return
        if not self.authed():
            return
        if p == "/":
            return self.send_file(STATIC / "index.html")
        if p.startswith("/static/"):
            return self.send_file(safe(STATIC, p[len("/static/"):]))
        if p.startswith("/videos/"):
            return self.send_file(safe(VIDEOS, p[len("/videos/"):]))
        if p == "/api/agent":
            return self.send_json(agent_state())
        if p == "/api/playbook":
            return self.send_json({"text": PLAYBOOK.read_text() if PLAYBOOK.exists() else ""})
        if p == "/api/voices":
            return self.send_json({"credit": _presets.get("credit", ""),
                                   "voices": [public_voice(v) for v in all_voices()]})
        if p.startswith("/voice-audio/"):
            v = find_voice(p.rsplit("/", 1)[1])
            return self.send_file(Path(v["path"])) if v else self.send_json({"error": "not found"}, 404)
        if p == "/api/config":
            cfg = env()
            return self.send_json({
                "has_llm": bool(cfg.get("LLM_API_KEY")),
                "has_key": bool(cfg.get("RUNPOD_API_KEY")),
                "has_endpoint": bool(cfg.get("RUNPOD_ENDPOINT_ID")),
            })
        if p == "/api/jobs":
            with _lock:
                jobs = sorted(_jobs.values(), key=lambda j: j["created"], reverse=True)
                return self.send_json(jobs)
        self.send_json({"error": "not found"}, 404)

    def retry(self, job_id):
        with _lock:
            job = _jobs.get(job_id)
        if not job:
            return self.send_json({"error": "not found"}, 404)
        if job["status"] not in DONE or job["status"] == "COMPLETED":
            return self.send_json({"error": "only failed jobs can be retried"}, 400)
        try:
            res = runpod("POST", f"retry/{job['runpod_id']}")
        except Exception as e:
            return self.send_json({"error": f"retry failed (RunPod keeps failed jobs only for a while): {e}"}, 502)
        with _lock:
            job.update(status=res.get("status", "IN_QUEUE"), error=None, finished=None, created=time.time())
            job.pop("warning", None)
            save_jobs()
        self.send_json(job)

    def do_POST(self):
        if self.path == "/login":
            n = min(int(self.headers.get("Content-Length") or 0), 4096)
            from urllib.parse import parse_qs
            pw = parse_qs(self.rfile.read(n).decode(errors="replace")).get("password", [""])[0]
            if APP_PASSWORD and hmac.compare_digest(pw.encode(), APP_PASSWORD.encode()):
                exp = int(time.time()) + SESSION_DAYS * 86400
                self.send_response(302)
                self.send_header("Set-Cookie", f"fs_session={_sign(exp)}; Path=/; Max-Age={SESSION_DAYS*86400}; HttpOnly; Secure; SameSite=Lax")
                self.send_header("Location", "/")
                self.end_headers()
            else:
                time.sleep(1)
                self.login_page("Wrong password")
            return
        if not self.authed():
            return
        if self.path == "/api/agent":
            n = min(int(self.headers.get("Content-Length") or 0), 12 * 1024 * 1024)
            try:
                return self.send_json(save_agent(json.loads(self.rfile.read(n) or b"{}")))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
        if self.path == "/api/playbook":
            n = min(int(self.headers.get("Content-Length") or 0), 300000)
            text = (json.loads(self.rfile.read(n) or b"{}").get("text") or "").strip()
            PLAYBOOK.parent.mkdir(parents=True, exist_ok=True)
            if text:
                PLAYBOOK.write_text(text)
            elif PLAYBOOK.exists():
                PLAYBOOK.unlink()
            return self.send_json({"ok": True, "chars": len(text)})
        if self.path == "/api/enhance":
            n = min(int(self.headers.get("Content-Length") or 0), 200000)
            try:
                return self.send_json(enhance_prompt(json.loads(self.rfile.read(n) or b"{}")))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
            except Exception as e:
                return self.send_json({"error": str(e)}, 502)
        if self.path == "/api/voices":
            n = int(self.headers.get("Content-Length") or 0)
            if n > 25 * 1024 * 1024:
                return self.send_json({"error": "Voice file too large"}, 413)
            try:
                return self.send_json(public_voice(add_user_voice(json.loads(self.rfile.read(n) or b"{}"))))
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
        m = re.fullmatch(r"/api/jobs/([0-9a-f]+)/retry", self.path)
        if m:
            return self.retry(m.group(1))
        if self.path != "/api/generate":
            return self.send_json({"error": "not found"}, 404)
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            return self.send_json({"error": "Images too large (60 MB max total)"}, 413)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
            self.send_json(submit(req))
        except ValueError as e:
            self.send_json({"error": str(e)}, 400)
        except Exception as e:
            self.send_json({"error": str(e)}, 502)

    def do_DELETE(self):
        if not self.authed():
            return
        mv = re.fullmatch(r"/api/voices/(u[0-9a-f]+)", self.path)
        if mv:
            vs = user_voices()
            v = next((x for x in vs if x["id"] == mv.group(1)), None)
            if not v:
                return self.send_json({"error": "not found"}, 404)
            Path(v["path"]).unlink(missing_ok=True)
            save_user_voices([x for x in vs if x is not v])
            return self.send_json({"ok": True})
        m = re.fullmatch(r"/api/jobs/([0-9a-f]+)", self.path)
        if not m:
            return self.send_json({"error": "not found"}, 404)
        with _lock:
            job = _jobs.pop(m.group(1), None)
            save_jobs()
        if not job:
            return self.send_json({"error": "not found"}, 404)
        if job["status"] not in DONE:
            try:
                runpod("POST", f"cancel/{job['runpod_id']}")
            except Exception:
                pass
        if job.get("video"):
            (VIDEOS / Path(job["video"]).name).unlink(missing_ok=True)
        self.send_json({"ok": True})


def safe(base: Path, rel: str) -> Path:
    p = (base / rel).resolve()
    return p if p.is_relative_to(base.resolve()) else base / "__nope__"


def main():
    VIDEOS.mkdir(parents=True, exist_ok=True)
    load_jobs()
    load_presets()
    threading.Thread(target=poller, daemon=True).start()
    if HOST not in ("127.0.0.1", "localhost") and not APP_PASSWORD:
        raise SystemExit("Refusing to listen publicly without APP_PASSWORD set")
    print(f"Flowstage running at http://{HOST}:{PORT} (login {'on' if APP_PASSWORD else 'off'})")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
