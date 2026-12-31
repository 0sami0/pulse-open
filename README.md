# PULSE Open — Local Shorts Retention Engine

Open-source local companion to **[PULSE Retention Studio](https://apps.microsoft.com/detail/9N23KB7XBZ5X?cid=pulse_open_readme)**.

Train a local short-form video retention analyzer on **your own MP4 folders** (`data/winners/` & `data/flops/`) using **open-weight Hugging Face encoders**:
- **Speech-to-Text + Word Timestamps:** `faster-whisper` `large-v3-turbo`
- **Audio / Prosody:** `microsoft/wavlm-large`
- **Video Motion:** `MCG-NJU/videomae-large-finetuned-kinetics`
- **Text / Narrative:** `Qwen/Qwen3-Embedding-8B`
- **Editing Physics:** OpenCV cut rate, motion energy & RMS silence ratio

## What You Get (New!)
- **Hook / Body / Ending Breakdown** — scores Opening Hook, Middle Body, and Ending Payoff with directional **Video / Audio / Script** sub-scores.
- **Interactive Retention Timeline** — 6–12 segment curve across your Short with weak-spot dip callouts and hover excerpts.
- **100% Local & Private** — no cloud, no account, no telemetry.
<img width="661" height="724" alt="Screenshot_2 cropped" src="https://github.com/user-attachments/assets/e077961e-c6e0-4341-94b9-bc2c705a0830" />
<img width="653" height="721" alt="Screenshot_1 cropped" src="https://github.com/user-attachments/assets/abcb87c6-797e-4c97-af53-cbfa5ba1a6d0" />

## Quick Start
1. Double-click **`run.bat`** (Windows) or run `./run.sh` (macOS/Linux).
2. Add at least 10 MP4s (100 each is the sweet spot) to `data/winners/` and 10 MP4s to `data/flops/` (aim for ~50/50 split, same niche).
3. Open `http://127.0.0.1:7860`, train your local model, drop in a new cut, and inspect the Hook/Body/Ending breakdown & Retention Timeline.

> **Hardware Note:** Full FP16 execution requires a strong GPU (~16–24 GB+ VRAM recommended; first run downloads ~18–22 GB from Hugging Face).

## Open PULSE vs. PULSE Studio (Microsoft Store)
| Feature | **Open PULSE (Free / Local)** | **PULSE Studio (Microsoft Store)** |
| :--- | :--- | :--- |
| **Accuracy** | **~73.2%** *(4,697 Shorts, sorted folders)* | **74.8% avg** *(9,852 Shorts, multiple niches)* |
| **Pre-trained niche models** | None (sort your own MP4s) | Multiple verified niche models ready |
| **Brand-new channels** | No (needs your own dataset) | Yes (0 upload history needed) |
| **Hardware needed** | Strong local GPU (~24 GB VRAM) | Any Windows 10/11 PC (runs in cloud) |
| **Hook / Body / Ending + Timeline** | Basic local breakdown | Calibrated cloud breakdown |
| **Premiere / Resolve / FCP Export** | No | Yes (`.xml`, `.edl`, `.fcpxml`) |
| **Script Hook Lab** | No | Yes (5 free daily checks) |
| **Creator Marketplace** | No | Earn `$0.05` per paid community audit |

- **Download PULSE Studio (3 free audits):** https://apps.microsoft.com/detail/9N23KB7XBZ5X?cid=pulse_open_readme
- **Website:** https://pulseretentionstudio.com/?cid=github_open
- **THE R.S.O. PROTOCOL eBook:** https://shilali4.gumroad.com/l/thersoprotocol
- **Cloud API Example:** see `examples/cloud_api.py`
