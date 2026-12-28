import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).parent.resolve()
MODELS_DIR = BASE_DIR / "local_models"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR.mkdir(exist_ok=True)
(DATA_DIR / "winners").mkdir(parents=True, exist_ok=True)
(DATA_DIR / "flops").mkdir(parents=True, exist_ok=True)

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}

# Open-weight encoders (pulled from Hugging Face on first run)
WHISPER_ID = os.environ.get("PULSE_OPEN_WHISPER", "large-v3-turbo")
WAVLM_ID = os.environ.get("PULSE_OPEN_WAVLM", "microsoft/wavlm-large")
VIDEOMAE_ID = os.environ.get("PULSE_OPEN_VIDEOMAE", "MCG-NJU/videomae-large-finetuned-kinetics")
TEXT_EMB_ID = os.environ.get("PULSE_OPEN_TEXT_EMB", "Qwen/Qwen3-Embedding-8B")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

_cache: dict[str, Any] = {}


def list_video_files(folder_path: str | Path) -> list[Path]:
    p = Path(folder_path)
    if not p.exists() or not p.is_dir():
        return []
    return sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS)


def get_device_info() -> dict:
    vram_gb = 0.0
    gpu_name = "CPU only"
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024 ** 3), 1)
        gpu_name = props.name
    return {
        "device": DEVICE,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "default_winners_dir": str(DATA_DIR / "winners"),
        "default_flops_dir": str(DATA_DIR / "flops"),
        "encoders": {
            "whisper": WHISPER_ID,
            "audio": WAVLM_ID,
            "vision": VIDEOMAE_ID,
            "text": TEXT_EMB_ID,
        },
    }


def _extract_audio_wav(video_path: str) -> tuple[np.ndarray, float]:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", wav_path],
            check=True,
        )
        import wave
        with wave.open(wav_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            dur = len(audio) / 16000.0
        return audio, dur
    except Exception:
        return np.zeros(16000, dtype=np.float32), 0.0
    finally:
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass


def _editing_physics(video_path: str, audio: np.ndarray) -> tuple[np.ndarray, dict]:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    diffs = []
    prev = None
    total = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        total += 1
        if total % max(1, int(round(fps / 4))) == 0:
            small = cv2.resize(frame, (160, 160))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None:
                diffs.append(float(np.mean(np.abs(gray - prev))))
            prev = gray
    cap.release()
    dur = max(0.1, total / max(1.0, fps))
    diff_arr = np.array(diffs, dtype=np.float32) if diffs else np.zeros(1, dtype=np.float32)
    cuts = int(np.sum(diff_arr > 28.0))
    cut_rate = float(cuts / dur)
    motion_mean = float(np.mean(diff_arr))
    motion_std = float(np.std(diff_arr))

    if len(audio) > 1600:
        win = 1600
        n_w = len(audio) // win
        rms = np.sqrt(np.mean(audio[: n_w * win].reshape(n_w, win) ** 2, axis=1) + 1e-8)
        silence_ratio = float(np.mean(rms < 0.015))
        rms_mean = float(np.mean(rms))
        rms_std = float(np.std(rms))
    else:
        silence_ratio, rms_mean, rms_std = 1.0, 0.0, 0.0

    vec = np.array([min(2.0, dur / 60.0), cut_rate, motion_mean / 50.0, motion_std / 50.0, silence_ratio, rms_mean, rms_std], dtype=np.float32)
    stats = {
        "duration_sec": round(dur, 1),
        "cut_rate_per_sec": round(cut_rate, 2),
        "motion_score": round(min(100.0, motion_mean * 2.5), 1),
        "silence_pct": round(silence_ratio * 100.0, 1),
        "estimated_cuts": cuts,
    }
    return vec, stats


def _load_whisper():
    if "whisper" not in _cache:
        from faster_whisper import WhisperModel
        ct = "float16" if DEVICE == "cuda" else "int8"
        _cache["whisper"] = WhisperModel(WHISPER_ID, device=DEVICE, compute_type=ct)
    return _cache["whisper"]


def _load_wavlm():
    if "wavlm" not in _cache:
        from transformers import AutoFeatureExtractor, WavLMModel
        fe = AutoFeatureExtractor.from_pretrained(WAVLM_ID)
        m = WavLMModel.from_pretrained(WAVLM_ID, torch_dtype=DTYPE).to(DEVICE).eval()
        _cache["wavlm"] = (fe, m)
    return _cache["wavlm"]


def _load_videomae():
    if "videomae" not in _cache:
        from transformers import AutoImageProcessor, VideoMAEModel
        ip = AutoImageProcessor.from_pretrained(VIDEOMAE_ID)
        m = VideoMAEModel.from_pretrained(VIDEOMAE_ID, torch_dtype=DTYPE).to(DEVICE).eval()
        _cache["videomae"] = (ip, m)
    return _cache["videomae"]


def _load_text_emb():
    if "text_emb" not in _cache:
        from sentence_transformers import SentenceTransformer
        _cache["text_emb"] = SentenceTransformer(TEXT_EMB_ID, device=DEVICE, model_kwargs={"torch_dtype": DTYPE})
    return _cache["text_emb"]


def _sample_video_frames(video_path: str, n: int = 16) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(n)]
    idxs = np.linspace(0, max(0, total - 1), n).astype(int)
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok:
            frames.append(cv2.cvtColor(cv2.resize(fr, (224, 224)), cv2.COLOR_BGR2RGB))
        else:
            frames.append(frames[-1] if frames else np.zeros((224, 224, 3), dtype=np.uint8))
    cap.release()
    return frames


def extract_features(video_path: str) -> tuple[np.ndarray, dict]:
    audio, _ = _extract_audio_wav(video_path)
    phys_vec, stats = _editing_physics(video_path, audio)

    w_model = _load_whisper()
    segs, _ = w_model.transcribe(audio, language="en", vad_filter=True)
    transcript = " ".join(s.text.strip() for s in segs).strip()
    stats["transcript"] = transcript[:600]
    wc = len(transcript.split())
    stats["words_per_sec"] = round(wc / max(1.0, stats["duration_sec"]), 2)

    t_model = _load_text_emb()
    t_vec = np.asarray(t_model.encode(transcript or "(no speech)", normalize_embeddings=True), dtype=np.float32)

    fe, wlm = _load_wavlm()
    a_clip = audio[: min(len(audio), 16000 * 12)]
    if len(a_clip) < 1600:
        a_clip = np.pad(a_clip, (0, 1600 - len(a_clip)))
    with torch.inference_mode():
        inp = fe(a_clip, sampling_rate=16000, return_tensors="pt")
        inp = {k: v.to(DEVICE, dtype=DTYPE if v.is_floating_point() else v.dtype) for k, v in inp.items()}
        a_out = wlm(**inp).last_hidden_state.mean(dim=1)[0].float().cpu().numpy()
    a_out = a_out / (np.linalg.norm(a_out) + 1e-8)

    ip, vmae = _load_videomae()
    frames = _sample_video_frames(video_path, n=16)
    with torch.inference_mode():
        vinp = ip(frames, return_tensors="pt")
        vinp = {k: v.to(DEVICE, dtype=DTYPE if v.is_floating_point() else v.dtype) for k, v in vinp.items()}
        v_out = vmae(**vinp).last_hidden_state.mean(dim=1)[0].float().cpu().numpy()
    v_out = v_out / (np.linalg.norm(v_out) + 1e-8)

    feat = np.concatenate([t_vec, a_out, v_out, phys_vec], axis=0).astype(np.float32)
    return feat, stats


def list_local_models() -> list[dict]:
    items = []
    for meta_p in sorted(MODELS_DIR.glob("*.json")):
        try:
            items.append(json.loads(meta_p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return items


def train_local_model_stream(name: str, winners_dir: str, flops_dir: str) -> Iterator[dict]:
    clean = "".join(c for c in name.strip() if c.isalnum() or c in "-_ ")[:40].strip() or "my_local_brain"
    slug = clean.lower().replace(" ", "_")

    win_files = list_video_files(winners_dir)
    flop_files = list_video_files(flops_dir)
    if len(win_files) < 10 or len(flop_files) < 10:
        raise ValueError(
            f"Need at least 10 video files in each folder (100 each is the sweet spot). Found {len(win_files)} winners, {len(flop_files)} flops."
        )

    total = len(win_files) + len(flop_files)
    yield {
        "stage": "init",
        "percent": 3,
        "current": 0,
        "total": total,
        "message": f"Found {len(win_files)} winners & {len(flop_files)} flops. Loading local encoders (first run downloads HF weights)...",
    }

    X_list, y_list = [], []
    done = 0

    for p in win_files:
        pct = 5 + int((done / total) * 80)
        yield {"stage": "winners", "percent": pct, "current": done, "total": total, "message": f"Analyzing winner {done + 1}/{len(win_files)}: {p.name}"}
        f, _ = extract_features(str(p))
        X_list.append(f)
        y_list.append(1)
        done += 1

    for idx_f, p in enumerate(flop_files, 1):
        pct = 5 + int((done / total) * 80)
        yield {"stage": "flops", "percent": pct, "current": done, "total": total, "message": f"Analyzing flop {idx_f}/{len(flop_files)}: {p.name}"}
        f, _ = extract_features(str(p))
        X_list.append(f)
        y_list.append(0)
        done += 1

    yield {"stage": "fitting", "percent": 90, "current": total, "total": total, "message": "Scaling features, cross-validating & fitting classifier..."}

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.int32)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(C=0.2, max_iter=1000)
    folds = min(5, len(win_files), len(flop_files))
    cv_acc = float(np.mean(cross_val_score(clf, Xs, y, cv=folds))) * 100.0 if folds >= 2 else 0.0
    clf.fit(Xs, y)

    np.savez(
        MODELS_DIR / f"{slug}.npz",
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        coef=clf.coef_[0].astype(np.float32),
        intercept=clf.intercept_.astype(np.float32),
    )
    meta = {
        "slug": slug,
        "name": clean,
        "winners": len(win_files),
        "flops": len(flop_files),
        "cv_accuracy": round(cv_acc, 1),
        "feature_dim": int(X.shape[1]),
        "winners_dir": str(winners_dir),
        "flops_dir": str(flops_dir),
    }
    (MODELS_DIR / f"{slug}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    yield {
        "stage": "done",
        "percent": 100,
        "current": total,
        "total": total,
        "message": f"Model '{clean}' ready ({meta['cv_accuracy']}% CV accuracy).",
        "model": meta,
    }


def audit_with_local_model(video_path: str, model_slug: str) -> dict:
    feat, stats = extract_features(video_path)
    npz_path = MODELS_DIR / f"{model_slug}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Local model '{model_slug}' not found. Train one first!")
    m = np.load(npz_path, allow_pickle=False)
    xs = (feat - m["mean"]) / (m["scale"] + 1e-8)
    logit = float(np.dot(xs, m["coef"]) + m["intercept"][0])
    prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0))))
    score = round(prob * 100.0, 1)
    return {
        "model": model_slug,
        "score": score,
        "verdict": "STRONG POTENTIAL" if score >= 62 else ("AVERAGE" if score >= 48 else "HIGH SWIPE RISK"),
        "stats": stats,
    }
