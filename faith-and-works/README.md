# Faith & Works — The Righteousness of Abraham

An animated explainer video of the lesson in `faith_and_works_transcript.pdf`:
Paul (Romans 4), James (James 2), and Hebrews (Hebrews 11) reading Genesis 15:6
from three vantage points — and why there is no contradiction between them.

**Deliverable:** `faith_and_works_lesson.mp4` — 1920×1080, 30 fps, 2:36,
with a synthesized ambient score.

## How it's built

| File | Role |
|---|---|
| `animation.html` | The entire animation: a deterministic canvas piece (8 scenes, chapter wipes, kinetic serif typography, drawn-on line illustrations, paper grain + vignette). `window.SEEK(frame)` renders any frame; open with `?play` in a browser for a live preview. |
| `render.mjs` | Drives headless Chromium (playwright-core) frame by frame and pipes PNGs into ffmpeg (libx264, CRF 18). `qc` mode renders individual still frames. |
| `make_audio.py` | Synthesizes the 156 s ambient score (numpy): warm pad chords in D, sparse pentatonic plucks, low root swells, soft feedback delay. Deterministic. |
| `fonts/` | EB Garamond, Cormorant Garamond, Inter (all SIL OFL, from Google Fonts). |

## Reproducing the render

```sh
python make_audio.py score.wav
PW_MODULE=<path-to>/playwright-core/index.mjs \
CHROMIUM=<path-to-chromium-binary> \
FFMPEG=<path-to-ffmpeg> \
node render.mjs video faith_and_works_lesson.mp4 score.wav
```

QC stills: `node render.mjs qc 200 1250 2700 ...` → `qc/qc_<frame>.png`.
