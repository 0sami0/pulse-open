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
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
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


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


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


def _read_video_cache(video_path: str, max_cached: int = 180) -> tuple[float, list[np.ndarray], np.ndarray, np.ndarray]:
    """Reads video once into compact 224x224 RGB frames (~4fps) + frame motion diffs."""
    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0
    total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps / 4.0)))
    if total_est > 0 and (total_est // step) > max_cached:
        step = max(1, total_est // max_cached)

    rgb_frames: list[np.ndarray] = []
    diffs: list[float] = []
    diff_times: list[float] = []
    prev_gray = None
    total = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if total % step == 0:
            small = cv2.resize(frame, (224, 224))
            gray = cv2.cvtColor(cv2.resize(small, (160, 160)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev_gray is not None:
                diffs.append(float(np.mean(np.abs(gray - prev_gray))))
                diff_times.append(float(total / fps))
            prev_gray = gray
            rgb_frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        total += 1
    cap.release()

    dur = max(0.5, float(total / fps))
    if not rgb_frames:
        rgb_frames = [np.zeros((224, 224, 3), dtype=np.uint8)]
    da = np.array(diffs, dtype=np.float32) if diffs else np.zeros(1, dtype=np.float32)
    dt = np.array(diff_times, dtype=np.float32) if diff_times else np.zeros(1, dtype=np.float32)
    return dur, rgb_frames, da, dt


def _sample_from_cache(rgb_frames: list[np.ndarray], dur: float, t0: float, t1: float, n: int = 16) -> list[np.ndarray]:
    if not rgb_frames:
        return [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(n)]
    m = len(rgb_frames)
    i0 = int(np.clip(round((t0 / max(dur, 0.1)) * (m - 1)), 0, m - 1))
    i1 = int(np.clip(round((t1 / max(dur, 0.1)) * (m - 1)), i0, m - 1))
    idxs = np.linspace(i0, i1, n).astype(int)
    return [rgb_frames[int(idx)] for idx in idxs]


def _window_physics(
    da: np.ndarray,
    dt: np.ndarray,
    audio: np.ndarray,
    t0: float,
    t1: float,
    dur_ref: float,
) -> tuple[np.ndarray, dict]:
    span = max(0.5, float(t1 - t0))
    mask = (dt >= t0) & (dt <= t1)
    d_win = da[mask] if np.any(mask) else da
    cuts = int(np.sum(d_win > 28.0))
    cut_rate = float(cuts / span)
    motion_mean = float(np.mean(d_win))
    motion_std = float(np.std(d_win))

    s0 = int(np.clip(t0 * 16000, 0, len(audio)))
    s1 = int(np.clip(t1 * 16000, s0, len(audio)))
    a_win = audio[s0:s1]
    if len(a_win) > 1600:
        win = 1600
        n_w = len(a_win) // win
        rms = np.sqrt(np.mean(a_win[: n_w * win].reshape(n_w, win) ** 2, axis=1) + 1e-8)
        silence_ratio = float(np.mean(rms < 0.015))
        rms_mean = float(np.mean(rms))
        rms_std = float(np.std(rms))
    else:
        silence_ratio, rms_mean, rms_std = 1.0, 0.0, 0.0

    vec = np.array(
        [min(2.0, dur_ref / 60.0), cut_rate, motion_mean / 50.0, motion_std / 50.0, silence_ratio, rms_mean, rms_std],
        dtype=np.float32,
    )
    stats = {
        "duration_sec": round(span, 1),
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


def _transcribe_with_words(audio: np.ndarray) -> tuple[str, list[tuple[float, float, str]]]:
    w_model = _load_whisper()
    words: list[tuple[float, float, str]] = []
    texts: list[str] = []
    try:
        segs, _ = w_model.transcribe(audio, language="en", vad_filter=True, word_timestamps=True)
        for seg in segs:
            if seg.text and seg.text.strip():
                texts.append(seg.text.strip())
            for w in getattr(seg, "words", None) or []:
                wt = str(w.word).strip()
                if wt:
                    words.append((float(w.start), float(w.end), wt))
    except Exception:
        try:
            segs, _ = w_model.transcribe(audio, language="en", vad_filter=True, word_timestamps=False)
            for seg in segs:
                if seg.text and seg.text.strip():
                    texts.append(seg.text.strip())
        except Exception:
            pass
    return " ".join(texts).strip(), words


def _slice_words(words: list[tuple[float, float, str]], t0: float, t1: float) -> str:
    return " ".join(w[2] for w in words if w[1] >= t0 and w[0] <= t1).strip()


def _encode_windows_batched(
    texts: list[str],
    audio: np.ndarray,
    rgb_frames: list[np.ndarray],
    da: np.ndarray,
    dt: np.ndarray,
    dur: float,
    windows: list[tuple[float, float]],
) -> tuple[np.ndarray, list[dict], tuple[int, int, int]]:
    """Encodes multiple (t0, t1) windows in batches. Returns (matrix, phys_stats, (t_dim, a_dim, v_dim))."""
    t_model = _load_text_emb()
    t_vecs = np.asarray(
        t_model.encode([tx or "(no speech)" for tx in texts], batch_size=8, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )

    fe, wlm = _load_wavlm()
    a_clips = []
    for t0, t1 in windows:
        s0 = int(np.clip(t0 * 16000, 0, len(audio)))
        s1 = int(np.clip(t1 * 16000, s0, min(len(audio), s0 + 16000 * 12)))
        clip = audio[s0:s1]
        if len(clip) < 1600:
            clip = np.pad(clip, (0, 1600 - len(clip)))
        a_clips.append(clip)

    a_parts = []
    with torch.inference_mode():
        for i in range(0, len(a_clips), 4):
            inp = fe(a_clips[i : i + 4], sampling_rate=16000, padding=True, return_tensors="pt")
            inp = {k: v.to(DEVICE, dtype=DTYPE if v.is_floating_point() else v.dtype) for k, v in inp.items()}
            ao = wlm(**inp).last_hidden_state.mean(dim=1).float().cpu().numpy()
            ao = ao / (np.linalg.norm(ao, axis=1, keepdims=True) + 1e-8)
            a_parts.append(ao)
    a_vecs = np.vstack(a_parts).astype(np.float32)

    ip, vmae = _load_videomae()
    v_parts = []
    with torch.inference_mode():
        for i in range(0, len(windows), 4):
            seqs = [_sample_from_cache(rgb_frames, dur, t0, t1, n=16) for t0, t1 in windows[i : i + 4]]
            vinp = ip(seqs, return_tensors="pt")
            vinp = {k: v.to(DEVICE, dtype=DTYPE if v.is_floating_point() else v.dtype) for k, v in vinp.items()}
            vo = vmae(**vinp).last_hidden_state.mean(dim=1).float().cpu().numpy()
            vo = vo / (np.linalg.norm(vo, axis=1, keepdims=True) + 1e-8)
            v_parts.append(vo)
    v_vecs = np.vstack(v_parts).astype(np.float32)

    phys_vecs = []
    phys_stats = []
    for t0, t1 in windows:
        pv, ps = _window_physics(da, dt, audio, t0, t1, dur_ref=dur)
        phys_vecs.append(pv)
        phys_stats.append(ps)
    p_mat = np.vstack(phys_vecs).astype(np.float32)

    mat = np.concatenate([t_vecs, a_vecs, v_vecs, p_mat], axis=1).astype(np.float32)
    return mat, phys_stats, (t_vecs.shape[1], a_vecs.shape[1], v_vecs.shape[1])


def extract_features(video_path: str) -> tuple[np.ndarray, dict]:
    audio, _ = _extract_audio_wav(video_path)
    dur, rgb_frames, da, dt = _read_video_cache(video_path)
    transcript, _ = _transcribe_with_words(audio)
    mat, stats_list, _ = _encode_windows_batched(
        [transcript], audio, rgb_frames, da, dt, dur, [(0.0, dur)]
    )
    stats = stats_list[0]
    stats["transcript"] = transcript[:600]
    wc = len(transcript.split())
    stats["words_per_sec"] = round(wc / max(1.0, stats["duration_sec"]), 2)
    return mat[0], stats


def _score_vector_breakdown(
    feat: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    dims: tuple[int, int, int],
) -> dict:
    """Computes overall % and directional Video / Audio / Script % contributions."""
    t_dim, a_dim, v_dim = dims
    xs = (feat - mean) / (scale + 1e-8)
    contrib = xs * coef
    i_t = t_dim
    i_a = t_dim + a_dim
    i_v = t_dim + a_dim + v_dim
    l_txt = float(np.sum(contrib[:i_t]))
    l_aud = float(np.sum(contrib[i_t:i_a]))
    l_vis = float(np.sum(contrib[i_a:i_v]))
    l_tot = float(np.sum(contrib) + intercept)
    return {
        "overall": round(_sigmoid(l_tot) * 100.0, 1),
        "txt": round(_sigmoid(l_txt * 0.8) * 100.0, 1),
        "aud": round(_sigmoid(l_aud * 0.8) * 100.0, 1),
        "vis": round(_sigmoid(l_vis * 0.8) * 100.0, 1),
        "logit": l_tot,
    }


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
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.005, max_iter=1000))
    folds = min(5, len(win_files), len(flop_files))
    if folds >= 2:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        cv_acc = float(np.mean(cross_val_score(pipe, X, y, cv=cv))) * 100.0
    else:
        cv_acc = 0.0
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(C=0.005, max_iter=1000).fit(Xs, y)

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
    npz_path = MODELS_DIR / f"{model_slug}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Local model '{model_slug}' not found. Train one first!")
    with np.load(npz_path, allow_pickle=False) as m:
        mean = m["mean"].astype(np.float32)
        scale = m["scale"].astype(np.float32)
        coef = m["coef"].astype(np.float32)
        intercept = float(m["intercept"][0])

    audio, _ = _extract_audio_wav(video_path)
    dur, rgb_frames, da, dt = _read_video_cache(video_path)
    transcript, words = _transcribe_with_words(audio)

    # 3 natural sections: Hook / Body / Ending
    hook_end = float(min(dur * 0.30, 4.0))
    if dur >= 4.0:
        hook_end = max(hook_end, 2.0)
    body_end = float(max(hook_end + 0.8, dur * 0.78))
    body_end = min(body_end, max(hook_end + 0.2, dur - 0.5))

    # 6-12 evenly spaced timeline segments (~4s each)
    n_seg = max(6, min(12, int(round(dur / 4.0))))
    step_dur = dur / n_seg
    seg_windows = [(round(i * step_dur, 2), round((i + 1) * step_dur, 2)) for i in range(n_seg)]

    all_windows = [(0.0, dur), (0.0, hook_end), (hook_end, body_end), (body_end, dur)] + seg_windows
    all_texts = [
        transcript,
        _slice_words(words, 0.0, hook_end) or " ".join(transcript.split()[:14]),
        _slice_words(words, hook_end, body_end),
        _slice_words(words, body_end, dur),
    ] + [_slice_words(words, t0, t1) for t0, t1 in seg_windows]

    mat, stats_list, dims = _encode_windows_batched(all_texts, audio, rgb_frames, da, dt, dur, all_windows)

    full_bd = _score_vector_breakdown(mat[0], mean, scale, coef, intercept, dims)
    hook_bd = _score_vector_breakdown(mat[1], mean, scale, coef, intercept, dims)
    body_bd = _score_vector_breakdown(mat[2], mean, scale, coef, intercept, dims)
    end_bd = _score_vector_breakdown(mat[3], mean, scale, coef, intercept, dims)

    raw_seg_bds = [_score_vector_breakdown(mat[4 + i], mean, scale, coef, intercept, dims) for i in range(n_seg)]
    raw_logits = np.array([b["logit"] for b in raw_seg_bds], dtype=np.float32)

    # Light smoothing preserves real dips while removing jagged noise
    smooth_logits = raw_logits.copy()
    if n_seg >= 3:
        for i in range(n_seg):
            if i == 0:
                smooth_logits[i] = 0.75 * raw_logits[i] + 0.25 * raw_logits[i + 1]
            elif i == n_seg - 1:
                smooth_logits[i] = 0.25 * raw_logits[i - 1] + 0.75 * raw_logits[i]
            else:
                smooth_logits[i] = 0.20 * raw_logits[i - 1] + 0.60 * raw_logits[i] + 0.20 * raw_logits[i + 1]

    timeline = []
    for i, (t0, t1) in enumerate(seg_windows):
        seg_score = round(_sigmoid(float(smooth_logits[i]) * 0.70) * 100.0, 1)
        timeline.append({
            "step": i + 1,
            "start_sec": round(t0, 1),
            "end_sec": round(t1, 1),
            "score": seg_score,
            "vis": raw_seg_bds[i]["vis"],
            "aud": raw_seg_bds[i]["aud"],
            "txt": raw_seg_bds[i]["txt"],
            "excerpt": (all_texts[4 + i] or "")[:120],
        })

    # Identify peak, weakest & top-3 weak spots
    scores_arr = np.array([t["score"] for t in timeline], dtype=np.float32)
    best_idx = int(np.argmax(scores_arr))
    worst_idx = int(np.argmin(scores_arr))
    weak_sorted = sorted(timeline, key=lambda x: x["score"])
    danger_zones = [
        {"start_sec": z["start_sec"], "end_sec": z["end_sec"], "score": z["score"], "excerpt": z["excerpt"]}
        for z in weak_sorted[:3]
        if z["score"] < min(58.0, full_bd["overall"] - 2.0) or z["step"] == timeline[worst_idx]["step"]
    ][:3]

    stats = stats_list[0]
    stats["transcript"] = transcript[:600]
    wc = len(transcript.split())
    stats["words_per_sec"] = round(wc / max(1.0, stats["duration_sec"]), 2)

    score = full_bd["overall"]
    return {
        "model": model_slug,
        "score": score,
        "verdict": "STRONG POTENTIAL" if score >= 62 else ("AVERAGE" if score >= 48 else "HIGH SWIPE RISK"),
        "stats": stats,
        "sections": {
            "hook": {
                "label": "Opening Hook",
                "start_sec": 0.0,
                "end_sec": round(hook_end, 1),
                "overall": hook_bd["overall"],
                "vis": hook_bd["vis"],
                "aud": hook_bd["aud"],
                "txt": hook_bd["txt"],
                "transcript": (all_texts[1] or "")[:200],
            },
            "body": {
                "label": "Middle Body",
                "start_sec": round(hook_end, 1),
                "end_sec": round(body_end, 1),
                "overall": body_bd["overall"],
                "vis": body_bd["vis"],
                "aud": body_bd["aud"],
                "txt": body_bd["txt"],
                "transcript": (all_texts[2] or "")[:220],
            },
            "ending": {
                "label": "Ending Payoff",
                "start_sec": round(body_end, 1),
                "end_sec": round(dur, 1),
                "overall": end_bd["overall"],
                "vis": end_bd["vis"],
                "aud": end_bd["aud"],
                "txt": end_bd["txt"],
                "transcript": (all_texts[3] or "")[:200],
            },
        },
        "timeline": timeline,
        "peak_moment": timeline[best_idx],
        "weakest_moment": timeline[worst_idx],
        "danger_zones": danger_zones,
    }
