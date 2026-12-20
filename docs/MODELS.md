# Models and licences

FindInFrame uses two models from the InsightFace `buffalo_l` pack:

| File | Role |
|---|---|
| `models/det_10g.onnx` | SCRFD face detector |
| `models/w600k_r50.onnx.part0-3` | ArcFace (ResNet-50) face recognition, split into 4 parts |

**Licence: non-commercial research use only.** To my knowledge, the InsightFace pretrained models are provided for non-commercial research purposes. Read the current terms at https://github.com/deepinsight/insightface before using this project, and especially before any commercial use or redistribution. The MIT licence in this repository covers the source code only, not these model files. If you need commercial use, replace the models with ones you are licensed to use.

## Why the recognition model is split
GitHub rejects files larger than 100 MB and `w600k_r50.onnx` is about 174 MB. It is stored as four parts (about 46 MB each) that the app downloads and joins in the browser. To rebuild the single file: `cat models/w600k_r50.onnx.part* > models/w600k_r50.onnx`. SHA-256 of the joined file: see `models/SHA256SUMS`.

## Verified behaviour
`npm test` runs the JavaScript detector and embedder on an image and compares them with Python InsightFace output. On the development check, the same 6 faces were found and every embedding had cosine similarity of at least 0.998 with the Python result.
