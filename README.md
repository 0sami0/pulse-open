# PULSE Open ? Local Shorts Retention Engine

Open-source local companion to **[PULSE Retention Studio](https://apps.microsoft.com/detail/9N23KB7XBZ5X?cid=pulse_open_readme)**.

Train your own local short-form video predictor on **your own MP4 folders** (`data/winners/` & `data/flops/`) using **open-weight Hugging Face encoders**:
- **Speech-to-Text:** `faster-whisper` `large-v3-turbo`
- **Audio / Prosody:** `microsoft/wavlm-large`
- **Video Motion:** `MCG-NJU/videomae-large-finetuned-kinetics`
- **Text / Narrative:** `Qwen/Qwen3-Embedding-8B`
- **Editing Physics:** OpenCV cut rate, motion energy & RMS silence ratio

## Quick Start
1. Double-click **`run.bat`** (Windows) or run `./run.sh` (macOS/Linux).
2. Add at least 10 MP4s (100 each is the sweet spot) to `data/winners/` and 10 MP4s to `data/flops/`. (try to keep it 50/50)
3. Open `http://127.0.0.1:7860`, click **Quick Guide**, train your model, and audit new cuts locally.

> **Hardware Note:** Full FP16 execution of these encoders requires a strong GPU (~20 to 24 GB+ VRAM recommended; first run downloads ~18 to 22 GB from Hugging Face).

## Honest 22-Brain Benchmark (4,697 Real Shorts, Exact Same 5-Fold Splits)
| System | 5-Fold Acc | AUC | Unseen Creator (WChAUC) | Hardware |
| :--- | :---: | :---: | :---: | :--- |
| **PULSE Open** (this repo, `StdSc + LogReg`) | **73.23%** | 0.8023 | 0.6321 *(single niche)* | ~20?24 GB+ local GPU |
| **PULSE V5** (legacy cloud T4) | 73.25% | 0.8052 | ? | Cloud T4 |
| **PULSE V6 Dual-Brain** (live cloud L4) | **74.83%** | **0.8198** | **0.7404** *(+10.8 pts w/ 90-ch Global Prior)* | Any Windows laptop (Cloud) |

> *Why publish honest numbers?* Open-source models genuinely hit ~73% when trained on 100+ single-niche Shorts on a beefy GPU. **PULSE Cloud** on the Microsoft Store removes the GPU/setup requirement and adds the 90-channel Global Prior so brand-new creators get strong scores on day one.

## Local Open vs. PULSE Cloud
| Feature | **PULSE Open (Free / Self-Hosted)** | **PULSE Cloud (Microsoft Store)** |
| :--- | :--- | :--- |
| Pre-trained niche Brains | None (train on your own MP4s) | Multiple verified niche models ready |
| Hardware needed | Strong local GPU (~24 GB VRAM) | Any Windows laptop |
| Audit speed | Local hardware dependent | ~2.5s warm |
| Proprietary V5 engine + Retention Timeline | Open baseline only | Full V5 + Premiere/Resolve/Final Cut export |
| Script Hook Lab + YouTube Studio sync | ? | Included (5 free daily Hook Checks) |

- **Download PULSE on Microsoft Store (3 free audits):** https://apps.microsoft.com/detail/9N23KB7XBZ5X?cid=pulse_open_readme
- **THE R.S.O. PROTOCOL eBook:** https://shilali4.gumroad.com/l/thersoprotocol
- **Cloud API Example:** see `examples/cloud_api.py`
