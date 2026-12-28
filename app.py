import os
import shutil
import tempfile
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
import uvicorn
from engine import (
    DATA_DIR,
    audit_with_local_model,
    get_device_info,
    list_local_models,
    train_local_model,
)

app = FastAPI(title="PULSE Open ? Local Flagship Edition")
UI_PATH = Path(__file__).parent / "ui.html"


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(UI_PATH.read_text(encoding="utf-8"))


@app.get("/api/info")
def info():
    return {
        **get_device_info(),
        "winners_count": len(list((DATA_DIR / "winners").glob("*.mp4"))),
        "flops_count": len(list((DATA_DIR / "flops").glob("*.mp4"))),
        "models": list_local_models(),
    }


@app.post("/api/train")
def train(name: str = Form("My Niche Model")):
    try:
        meta = train_local_model(name)
        return {"ok": True, "model": meta}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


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
    uvicorn.run(app, host="127.0.0.1", port=7860)
