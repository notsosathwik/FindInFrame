// SCRFD face detector (InsightFace det_10g). Pure JS pre/post-processing; works in browser and Node.
// `ort` is an onnxruntime module (onnxruntime-web or onnxruntime-node).
const STRIDES = [8, 16, 32];
const NUM_ANCHORS = 2;

export function nms(dets, thresh) {
  const order = dets.map((_, i) => i).sort((a, b) => dets[b].score - dets[a].score);
  const keep = [];
  while (order.length) {
    const i = order.shift();
    keep.push(i);
    const a = dets[i].box;
    for (let k = order.length - 1; k >= 0; k--) {
      const b = dets[order[k]].box;
      const xx1 = Math.max(a[0], b[0]), yy1 = Math.max(a[1], b[1]);
      const xx2 = Math.min(a[2], b[2]), yy2 = Math.min(a[3], b[3]);
      const w = Math.max(0, xx2 - xx1 + 1), h = Math.max(0, yy2 - yy1 + 1);
      const inter = w * h;
      const areaA = (a[2] - a[0] + 1) * (a[3] - a[1] + 1);
      const areaB = (b[2] - b[0] + 1) * (b[3] - b[1] + 1);
      if (inter / (areaA + areaB - inter) > thresh) order.splice(k, 1);
    }
  }
  return keep.map((i) => dets[i]);
}

// img: {data: Uint8ClampedArray|Uint8Array RGBA, width, height}
export async function detectFaces(ort, session, img, { size = 640, thresh = 0.5, nmsThresh = 0.4 } = {}) {
  const { width: W, height: H } = img;
  const imRatio = H / W;
  let newH, newW;
  if (imRatio > 1) { newH = size; newW = Math.round(newH / imRatio); }
  else { newW = size; newH = Math.round(newW * imRatio); }
  const scale = newH / H;
  // resize (bilinear, matches cv2.resize INTER_LINEAR closely) into top-left of a size x size zero canvas
  const plane = size * size;
  const input = new Float32Array(3 * plane);
  const pad = (0 - 127.5) / 128;
  input.fill(pad);
  const sx = W / newW, sy = H / newH;
  for (let y = 0; y < newH; y++) {
    const fy = (y + 0.5) * sy - 0.5;
    const y0 = Math.max(0, Math.floor(fy)), y1 = Math.min(H - 1, y0 + 1), wy = Math.min(1, Math.max(0, fy - y0));
    for (let x = 0; x < newW; x++) {
      const fx = (x + 0.5) * sx - 0.5;
      const x0 = Math.max(0, Math.floor(fx)), x1 = Math.min(W - 1, x0 + 1), wx = Math.min(1, Math.max(0, fx - x0));
      for (let c = 0; c < 3; c++) {
        const p00 = img.data[(y0 * W + x0) * 4 + c], p01 = img.data[(y0 * W + x1) * 4 + c];
        const p10 = img.data[(y1 * W + x0) * 4 + c], p11 = img.data[(y1 * W + x1) * 4 + c];
        const v = (p00 * (1 - wx) + p01 * wx) * (1 - wy) + (p10 * (1 - wx) + p11 * wx) * wy;
        input[c * plane + y * size + x] = (v - 127.5) / 128; // RGB order
      }
    }
  }
  const feeds = { [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, size, size]) };
  const out = await session.run(feeds);
  const names = session.outputNames;
  const dets = [];
  for (let idx = 0; idx < 3; idx++) {
    const stride = STRIDES[idx];
    const scores = out[names[idx]].data;
    const bbox = out[names[idx + 3]].data;
    const kps = out[names[idx + 6]].data;
    const fw = Math.floor(size / stride), fh = Math.floor(size / stride);
    let n = 0;
    for (let r = 0; r < fh; r++) {
      for (let c = 0; c < fw; c++) {
        for (let a = 0; a < NUM_ANCHORS; a++, n++) {
          if (scores[n] < thresh) continue;
          const cx = c * stride, cy = r * stride;
          const box = [
            (cx - bbox[n * 4] * stride) / scale, (cy - bbox[n * 4 + 1] * stride) / scale,
            (cx + bbox[n * 4 + 2] * stride) / scale, (cy + bbox[n * 4 + 3] * stride) / scale,
          ];
          const pts = [];
          for (let k = 0; k < 5; k++) {
            pts.push([(cx + kps[n * 10 + k * 2] * stride) / scale, (cy + kps[n * 10 + k * 2 + 1] * stride) / scale]);
          }
          dets.push({ box, score: scores[n], kps: pts });
        }
      }
    }
  }
  return nms(dets, nmsThresh);
}
