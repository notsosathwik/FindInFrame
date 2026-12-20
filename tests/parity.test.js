// Checks the JS pipeline against reference output produced by Python InsightFace (buffalo_l).
// Usage: node tests/parity.test.js <image.jpg> <py_ref.json>
import fs from 'node:fs';
import * as ort from 'onnxruntime-node';
import jpeg from 'jpeg-js';
import { detectFaces } from '../src/lib/scrfd.js';
import { embedFace } from '../src/lib/embed.js';
import { dot } from '../src/lib/match.js';

const [imgPath = 'tests/sample.jpg', refPath = 'tests/py_ref.json'] = process.argv.slice(2);
const img = jpeg.decode(fs.readFileSync(imgPath), { useTArray: true });
const ref = JSON.parse(fs.readFileSync(refPath));
const det = await ort.InferenceSession.create('models/det_10g.onnx');
const rec = await ort.InferenceSession.create('models/w600k_r50.onnx');
const faces = (await detectFaces(ort, det, img)).sort((a, b) => b.score - a.score);
console.log(`JS found ${faces.length} faces, Python found ${ref.length}`);
let worst = 1;
for (const f of faces) {
  const e = await embedFace(ort, rec, img, f.kps);
  // match each JS face to the Python face with the closest box
  let best = null, bd = 1e9;
  for (const r of ref) {
    const d = Math.abs(r.box[0] - f.box[0]) + Math.abs(r.box[1] - f.box[1]);
    if (d < bd) { bd = d; best = r; }
  }
  const cos = dot(e, Float32Array.from(best.emb));
  worst = Math.min(worst, cos);
  console.log(`box offset ${bd.toFixed(1)}px | embedding cosine vs Python ${cos.toFixed(4)}`);
}
console.log(worst > 0.98 && faces.length === ref.length ? `PASS (worst cosine ${worst.toFixed(4)})` : `FAIL (worst cosine ${worst.toFixed(4)})`);
process.exit(worst > 0.98 && faces.length === ref.length ? 0 : 1);
