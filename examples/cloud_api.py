"""Optional: Call PULSE Cloud (V5 T4 GPU, ~2.5s, pre-trained niche Brains)."""
import os
import sys
import httpx

API_KEY = os.environ.get("PULSE_API_KEY", "pulse_live_YOUR_KEY_HERE")
BRAIN_ID = os.environ.get("PULSE_BRAIN_ID", "PASTE_BRAIN_ID")
VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else "short.mp4"

resp = httpx.post(
    "https://shilali003--pulse-ai-gpu-api.us-east.modal.run/api/v1/inspect",
    headers={"X-API-Key": API_KEY},
    data={"brain_id": BRAIN_ID},
    files={"video": (os.path.basename(VIDEO_PATH), open(VIDEO_PATH, "rb"), "video/mp4")},
    timeout=180.0,
)
resp.raise_for_status()
print(resp.json())
