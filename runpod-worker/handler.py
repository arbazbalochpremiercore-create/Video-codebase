"""RunPod serverless worker for HyperFlow H3 Flash (video + audio generation).

Input (job["input"]):
  prompt        str   required
  task          str   "t2va" | "fl2va" | "ref2va"  (default: auto from inputs)
  image         str   first frame: URL or base64 (fl2va)
  last_image    str   last frame: URL or base64 (fl2va, optional)
  references    list  URLs or base64 images (ref2va, max 9)
  num_frames    int   124..362, default 124 (5.2 s @ 24 fps)
  steps         int   4 | 6 | 8, default 6
  seed          int   default random
  height/width  int   multiples of 32, optional

Output:
  {"video_url": ...} if S3 bucket env vars are set, else {"video_base64": ...}
  plus seed, task, num_frames, seconds.
"""

import base64
import gc
import inspect
import io
import os
import random
import re
import tempfile
import time
import uuid

# Keep weights and compiled Triton kernels on the network volume so cold starts reuse them.
VOLUME = os.environ.get("VOLUME_PATH", "/runpod-volume")
if os.path.isdir(VOLUME):
    os.environ.setdefault("HF_HOME", os.path.join(VOLUME, "hf"))
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(VOLUME, "triton-cache"))

import traceback

import requests
import runpod

# Heavy imports are guarded so an import failure is reported through the job
# result instead of crash-looping the worker.
IMPORT_ERROR = None
try:
    import torch
    from diffusers.utils.export_utils import encode_video
    from hyperflow_h3_flash import load_pipeline
    from PIL import Image
except Exception:
    IMPORT_ERROR = traceback.format_exc()
    print("[hyperflow] IMPORT FAILED\n" + IMPORT_ERROR, flush=True)
LOAD_ERROR = None

DEFAULT_TASK = os.environ.get("DEFAULT_TASK", "t2va")
OFFLOAD = os.environ.get("OFFLOAD", "auto")  # auto | none | model | stream
TEXT_ENCODER_PRECISION = os.environ.get("TEXT_ENCODER_PRECISION", "bf16")  # bf16 | fp8 (fp8 needs torch>=2.9 hub kernels)
# "auto" picks FlashAttention-3 on Hopper, which needs torch>=2.9; sdpa works everywhere.
ATTENTION = os.environ.get("ATTENTION", "sdpa")  # auto | sdpa | fa3
FPS = 24

_pipes = {}


def _load(task: str):
    """Load one task pipeline at a time (they don't all fit in memory together)."""
    if task in _pipes:
        return _pipes[task]
    for k in list(_pipes):
        del _pipes[k]
    gc.collect()
    torch.cuda.empty_cache()

    wanted = {
        "device": "cuda",
        "offload": OFFLOAD,
        "text_encoder_precision": TEXT_ENCODER_PRECISION,
        "attention_backend": ATTENTION,
    }
    try:
        params = inspect.signature(load_pipeline).parameters
        accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
        kwargs = {k: v for k, v in wanted.items() if accepts_kwargs or k in params}
    except (TypeError, ValueError):
        kwargs = {}
    skipped = set(wanted) - set(kwargs)
    if skipped:
        print(f"[hyperflow] load_pipeline does not accept {sorted(skipped)}; using package defaults")

    t0 = time.time()
    print(f"[hyperflow] loading pipeline '{task}' with {kwargs}")
    _pipes[task] = load_pipeline(task, **kwargs)
    print(f"[hyperflow] loaded '{task}' in {time.time() - t0:.1f}s")
    return _pipes[task]


def _bytes(src: str) -> bytes:
    if src.startswith(("http://", "https://")):
        r = requests.get(src, timeout=60)
        r.raise_for_status()
        return r.content
    if src.startswith("data:"):
        src = src.split(",", 1)[1]
    return base64.b64decode(src)


def _image(src: str) -> Image.Image:
    return Image.open(io.BytesIO(_bytes(src))).convert("RGB")


def _upload_or_encode(path: str, job_id: str) -> dict:
    if os.environ.get("BUCKET_ENDPOINT_URL"):
        from runpod.serverless.utils import rp_upload

        url = rp_upload.upload_file_to_bucket(
            file_name=f"{job_id}.mp4", file_location=path
        )
        return {"video_url": url}
    with open(path, "rb") as f:
        return {"video_base64": base64.b64encode(f.read()).decode()}


def handler(job):
    if IMPORT_ERROR:
        return {"error": "worker import failed", "traceback": IMPORT_ERROR[-4000:]}
    try:
        return _handle(job)
    except Exception:
        tb = traceback.format_exc()
        print("[hyperflow] JOB FAILED\n" + tb, flush=True)
        return {"error": "generation failed", "traceback": tb[-4000:]}


def _handle(job):
    inp = job.get("input") or {}
    prompt = inp.get("prompt")
    if not prompt:
        return {"error": "input.prompt is required"}

    if inp.get("task"):
        task = inp["task"]
    elif inp.get("references"):
        task = "ref2va"
    elif inp.get("image"):
        task = "fl2va"
    else:
        task = DEFAULT_TASK
    if task not in ("t2va", "fl2va", "ref2va"):
        return {"error": f"unknown task '{task}'"}

    steps = int(inp.get("steps", 6))
    if steps not in (4, 6, 8):
        return {"error": "steps must be 4, 6 or 8"}
    num_frames = int(inp.get("num_frames", 124))
    if not 124 <= num_frames <= 362:
        return {"error": "num_frames must be between 124 and 362"}
    seed = int(inp.get("seed", random.randint(0, 2**31 - 1)))

    call = {
        "prompt": prompt,
        "num_frames": num_frames,
        "num_inference_steps": steps,
        "generator": torch.Generator().manual_seed(seed),
        "output": ["videos", "audio", "sampling_rate"],
    }
    for key in ("height", "width"):
        if inp.get(key):
            v = int(inp[key])
            if v % 32:
                return {"error": f"{key} must be a multiple of 32"}
            call[key] = v
    try:
        if task == "fl2va":
            if not inp.get("image"):
                return {"error": "fl2va needs input.image"}
            call["image"] = _image(inp["image"])
            if inp.get("last_image"):
                call["last_image"] = _image(inp["last_image"])
        elif task == "ref2va":
            refs = inp.get("references") or []
            # Entries: a plain string (image URL/base64) or {"type": "image"|"audio", "data": ..., "ext": ...}.
            refs = [r if isinstance(r, dict) else {"type": "image", "data": r} for r in refs]
            images = [r for r in refs if r.get("type", "image") == "image"]
            audios = [r for r in refs if r.get("type") == "audio"]
            if not images or len(images) > 9:
                return {"error": "ref2va needs 1-9 reference images (voices cannot be the only reference)"}
            if len(audios) > 3:
                return {"error": "at most 3 voice/audio references"}
            # MiniMax-H3 wants its own reference objects, built from files.
            from diffusers.modular_pipelines.minimax_h3 import (
                MiniMaxH3AudioReference,
                MiniMaxH3ImageReference,
            )

            ref_dir = tempfile.mkdtemp(prefix="refs-")
            call["references"] = []
            n_img = n_aud = 0
            for r in refs:
                if r.get("type") == "audio":
                    n_aud += 1
                    ext = re.sub(r"[^a-z0-9]", "", (r.get("ext") or "wav").lower())[:5] or "wav"
                    path = os.path.join(ref_dir, f"audio{n_aud}.{ext}")
                    with open(path, "wb") as f:
                        f.write(_bytes(r["data"]))
                    call["references"].append(MiniMaxH3AudioReference.from_file(path))
                else:
                    n_img += 1
                    path = os.path.join(ref_dir, f"ref{n_img}.png")
                    _image(r["data"]).save(path)
                    call["references"].append(MiniMaxH3ImageReference.from_file(path))
    except Exception as e:  # bad URL / bad base64
        return {"error": f"could not read input image: {e}"}

    pipe = _load(task)
    t0 = time.time()
    with torch.inference_mode():
        out = pipe(**call)
    gen_s = time.time() - t0

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "out.mp4")
        encode_video(
            out["videos"][0],
            fps=FPS,
            output_path=path,
            audio=out["audio"][0],
            audio_sample_rate=out["sampling_rate"],
        )
        result = _upload_or_encode(path, job.get("id") or uuid.uuid4().hex)

    result.update(
        {
            "task": task,
            "seed": seed,
            "num_frames": num_frames,
            "steps": steps,
            "seconds": round(num_frames / FPS, 2),
            "generation_time_s": round(gen_s, 1),
        }
    )
    return result


if __name__ == "__main__":
    # Warm the default pipeline at worker start so the first job doesn't pay for it twice.
    if os.environ.get("PRELOAD", "1") == "1" and not IMPORT_ERROR:
        try:
            _load(DEFAULT_TASK)
        except Exception:
            LOAD_ERROR = traceback.format_exc()
            print("[hyperflow] PRELOAD FAILED (jobs will retry the load)\n" + LOAD_ERROR, flush=True)
    runpod.serverless.start({"handler": handler})
