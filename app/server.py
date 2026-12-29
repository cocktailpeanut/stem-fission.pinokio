"""Web server: one song at a time, kept until the next song or a restart."""

import os
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
import zipfile
from pathlib import Path
from typing import Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from stem_fission import save_wav

import engine

ROOT = Path(__file__).parent
DATA = ROOT / "data"
THEME = ROOT / "theme.txt"  # kept here because browser storage is tied to the port, which can change
MODEL = {"fast": "v1-Small", "best": "v1-Large"}
STEMS = ("vocals", "drums", "bass", "other")
MAX_MINUTES = 30

app = FastAPI(title="Stem Fission")
lock = threading.Lock()
job = None  # the current or last job
loaded = (None, None)  # model name and separator, kept in system memory between songs


def quality(model):
    """v1-Large improves with extra passes, but each takes too long outside of CUDA and ROCm GPUs."""
    if model == "v1-Large":
        return "high" if engine.pick_device().type == "cuda" else "medium"
    return None  # the model's default


def public(state):
    if state is None:
        return None
    eta = None
    if state["status"] == "separating" and state["progress"] > 0.03:
        eta = (time.time() - state["started"]) * (1 / state["progress"] - 1)
    keys = ("id", "name", "quality", "status", "progress", "error")
    return {**{key: state[key] for key in keys}, "eta": eta, "stems": STEMS if state["status"] == "done" else []}


def separate(state, source):
    global loaded

    def progress(fraction):
        state["progress"] = fraction
        if state["cancel"]:
            raise engine.Cancelled

    def stage(status):
        state.update(status=status, progress=0, started=time.time())
        progress(0)

    try:
        stage("preparing")
        waveform = engine.decode(source)
        if waveform.shape[1] > MAX_MINUTES * 60 * engine.SAMPLE_RATE:
            raise ValueError(f"Songs can be up to {MAX_MINUTES} minutes long.")
        model = MODEL[state["quality"]]
        if not engine.is_downloaded(model):
            stage("downloading")
            engine.download(model, progress)
        stage("loading")
        if loaded[0] != model:
            loaded = (None, None)  # frees the other model first
            engine.free_memory()
            loaded = (model, engine.LowMemorySeparator.load(model, quality(model)))
        stage("separating")
        stems = loaded[1].run(waveform, progress)
        stage("saving")
        for index, name in enumerate(STEMS):
            wav = source.parent / f"{name}.wav"
            save_wav(wav, stems[name], engine.SAMPLE_RATE)
            command = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(wav), "-b:a", "320k", str(wav.with_suffix(".mp3"))]
            subprocess.run(command, check=True)
            progress((index + 1) / len(STEMS))
        state["status"] = "done"
    except engine.Cancelled:
        state["status"] = "cancelled"
    except ValueError as error:
        state.update(status="error", error=str(error))
    except torch.OutOfMemoryError:
        traceback.print_exc()
        state.update(status="error", error="The GPU ran out of memory. Close other apps that use it, or choose Fast.")
    except Exception as error:
        traceback.print_exc()
        state.update(status="error", error=f"Something went wrong: {error}")
    finally:
        source.unlink(missing_ok=True)
        engine.free_memory()


def busy():
    return job is not None and job["status"] not in ("done", "cancelled", "error")


@app.get("/api/info")
def info():
    return {"device": engine.device_name(), "downloaded": {q: engine.is_downloaded(m) for q, m in MODEL.items()}}


@app.post("/api/separate")
async def start(request: Request, name: str = "song", quality: Literal["fast", "best"] = "fast"):
    """Starts separating the audio file sent as the request body."""
    global job
    with lock:
        if busy():
            raise HTTPException(409, "Another song is still being separated.")
        if job:
            shutil.rmtree(DATA / job["id"], ignore_errors=True)
        title = re.sub(r'[\x00-\x1f<>:"/\\|?*]', "", Path(name).stem).strip(" .")[:120] or "song"
        state = job = {
            "id": uuid.uuid4().hex, "name": title, "quality": quality, "status": "uploading",
            "progress": 0, "error": None, "cancel": False, "started": time.time(),
        }
    folder = DATA / state["id"]
    try:
        folder.mkdir(parents=True)
        source = folder / "source"
        with source.open("wb") as file:
            async for block in request.stream():
                file.write(block)
        if not source.stat().st_size:
            raise HTTPException(400, "The file is empty.")
    except BaseException:  # includes a client that disconnects
        state.update(status="error", error="The upload did not finish.")
        raise
    threading.Thread(target=separate, args=(state, source), daemon=True).start()
    return public(state)


@app.get("/api/job")
def current():
    """The current or last job, or null."""
    return public(job)


@app.post("/api/cancel")
def cancel():
    if busy():
        job["cancel"] = True
    return public(job)


def finished(job_id):
    if job is None or job["id"] != job_id or job["status"] != "done":
        raise HTTPException(404, "These stems are no longer available.")
    return DATA / job_id, job["name"]


@app.get("/api/stems/{job_id}/all.zip")
def download_all(job_id: str, format: Literal["wav", "mp3"] = "wav"):
    folder, name = finished(job_id)
    target = folder / f"{format}.zip"
    with lock:
        if not target.exists():
            partial = folder / f"{format}.zip.part"
            with zipfile.ZipFile(partial, "w") as archive:  # stored: audio hardly compresses
                for stem in STEMS:
                    archive.write(folder / f"{stem}.{format}", f"{name}/{stem}.{format}")
            partial.replace(target)
    return FileResponse(target, filename=f"{name} stems ({format}).zip")


@app.get("/api/stems/{job_id}/{stem}.{format}")
def download_stem(job_id: str, stem: Literal[STEMS], format: Literal["wav", "mp3"]):
    folder, name = finished(job_id)
    return FileResponse(folder / f"{stem}.{format}", filename=f"{name} - {stem}.{format}")


@app.get("/theme.js", include_in_schema=False)
def theme():
    """Sets the theme before the page is drawn. Until one is chosen, it starts with the one the computer uses."""
    saved = THEME.read_text().strip() if THEME.exists() else ""
    value = f'"{saved}"' if saved in ("light", "dark") else 'matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"'
    return Response(f"document.documentElement.dataset.theme = {value}\n", media_type="text/javascript", headers={"Cache-Control": "no-store"})


@app.post("/api/theme", include_in_schema=False)
def save_theme(value: Literal["light", "dark"]):
    THEME.write_text(value)
    return {"theme": value}


class FreshFiles(StaticFiles):
    """Makes browsers check for a newer page each time, so an update is not hidden by an old copy."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", FreshFiles(directory=ROOT / "static", html=True))

if __name__ == "__main__":
    shutil.rmtree(DATA, ignore_errors=True)
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 7860)), access_log=False)
