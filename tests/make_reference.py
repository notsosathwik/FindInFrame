"""Create tests/py_ref.json (Python InsightFace output) for tests/parity.test.js.
Usage: pip install insightface onnxruntime opencv-python-headless
       python tests/make_reference.py path/to/photo_with_faces.jpg
Then copy the photo to tests/sample.jpg and run: npm test"""
import sys, json, cv2
from insightface.app import FaceAnalysis
img = cv2.imread(sys.argv[1])
app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'], allowed_modules=['detection', 'recognition'])
app.prepare(ctx_id=-1, det_size=(640, 640))
fs = sorted(app.get(img), key=lambda f: -f.det_score)
json.dump([{'box': f.bbox.tolist(), 'score': float(f.det_score), 'emb': f.normed_embedding.tolist()} for f in fs], open('tests/py_ref.json', 'w'))
print(len(fs), 'faces written to tests/py_ref.json')
