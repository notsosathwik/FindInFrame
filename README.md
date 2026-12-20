# FindInFrame

Find where a person appears in a video, entirely in your browser. Nothing is uploaded.

Give it a few reference photos or short clips of a person and a video to search. It samples frames, detects faces, compares them with your reference, and returns a ranked list of timestamps to review. Scan the whole video, only chosen time ranges, or only the areas around timestamps you already suspect.

## Features
- Reference from photos or selfie clips, with automatic outlier flagging and click-to-remove
- Whole video, time ranges, or "around these timestamps ± N seconds", plus skip ranges
- Adjustable settings with plain-language hints and Fast / Balanced / Thorough presets
- Small-face mode (zoomed tiles) for distant faces
- Ranked results with thumbnails, jump-to-moment, optional `?t=` source links, CSV and JSON export
- Runs locally with onnxruntime-web (WebGPU when available, otherwise WebAssembly)

## Run it
The app is static but must be served over HTTP (not opened as a file):

```bash
python3 -m http.server 8080      # then open http://localhost:8080
```

Or enable GitHub Pages for this repository (Settings, Pages, deploy from the main branch, root folder).

Use a recent Chrome or Edge for WebGPU. Videos should be H.264 MP4 at 1080p or 1440p. 4K or AV1 files may seek slowly or not play.

## Status (v0.1)
- Tested: the detector, embedder and matcher produce the same results as Python InsightFace, and the timestamp and range engine has unit tests (`npm install && npm test`, after generating `tests/py_ref.json` with `tests/make_reference.py`).
- **Not yet tested in a real browser by the author.** Expect rough edges in the UI. Please open issues.
- Not yet implemented: resume after closing the tab (IndexedDB), sharpest-frame picker, running inference in a Web Worker, cross-origin isolation for multi-threaded WebAssembly.

## Limits
Browser speed is far below a GPU notebook. Small, blurry or compressed faces give weak scores, so treat results as candidates to review by eye. See [docs/TUNING.md](docs/TUNING.md).

## Licence and responsible use
Code: MIT. **Models: InsightFace `buffalo_l`, non-commercial research use only** (see [docs/MODELS.md](docs/MODELS.md)). Read [docs/RESPONSIBLE_USE.md](docs/RESPONSIBLE_USE.md) before using.
