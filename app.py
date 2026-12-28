import json
import os
import shutil
import subprocess
import sys
import tempfile
import webbrowser
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
import uvicorn

from engine import (
    DATA_DIR,
    audit_with_local_model,
    get_device_info,
    list_local_models,
    list_video_files,
    train_local_model_stream,
)

app = FastAPI(title="PULSE open ? Local Retention Studio")
UI_PATH = Path(__file__).parent / "ui.html"


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(UI_PATH.read_text(encoding="utf-8"))


@app.get("/api/info")
def info():
    return {
        **get_device_info(),
        "winners_count": len(list_video_files(DATA_DIR / "winners")),
        "flops_count": len(list_video_files(DATA_DIR / "flops")),
        "models": list_local_models(),
    }


@app.post("/api/count-folder")
def count_folder(path: str = Form("")):
    cleaned = path.strip()
    if not cleaned:
        return {"exists": False, "count": 0}
    p = Path(cleaned)
    return {"exists": p.exists() and p.is_dir(), "count": len(list_video_files(p))}


@app.get("/api/pick-folder")
def pick_folder(title: str = "Select Folder"):
    code = (
        "import tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
        f"print(filedialog.askdirectory(title={title!r}) or '')"
    )
    try:
        out = subprocess.check_output([sys.executable, "-c", code], text=True, timeout=180).strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Folder picker unavailable: {e}")
    return {"path": out, "count": len(list_video_files(out)) if out else 0}


@app.post("/api/train-stream")
def train_stream(
    name: str = Form("My Niche Model"),
    winners_dir: str = Form(""),
    flops_dir: str = Form(""),
):
    w_dir = winners_dir.strip() or str(DATA_DIR / "winners")
    f_dir = flops_dir.strip() or str(DATA_DIR / "flops")

    def event_gen():
        try:
            for evt in train_local_model_stream(name, w_dir, f_dir):
                yield json.dumps(evt) + "\n"
        except Exception as e:
            yield json.dumps({"stage": "error", "percent": 0, "message": str(e)}) + "\n"

    return StreamingResponse(event_gen(), media_type="application/x-ndjson")


@app.post("/api/audit")
async def audit(video: UploadFile = File(...), model_slug: str = Form(...)):
    suffix = Path(video.filename or "clip.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        shutil.copyfileobj(video.file, tf)
        tmp_path = tf.name
    try:
        return audit_with_local_model(tmp_path, model_slug)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


if __name__ == "__main__":
    if os.environ.get("PULSE_OPEN_NO_BROWSER") != "1":
        threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:7860")).start()
    uvicorn.run(app, host="127.0.0.1", port=7860)
