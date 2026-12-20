// ArcFace embedding (InsightFace w600k_r50): align to 112x112, run model, L2-normalise.
const DST = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];

// Least-squares similarity transform (Umeyama) mapping src points to DST. Returns [a, b, tx, ty]:
// x' = a*x - b*y + tx ; y' = b*x + a*y + ty
export function similarity(src, dst = DST) {
  const n = src.length;
  let mx = 0, my = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) { mx += src[i][0]; my += src[i][1]; dx += dst[i][0]; dy += dst[i][1]; }
  mx /= n; my /= n; dx /= n; dy /= n;
  let num1 = 0, num2 = 0, den = 0;
  for (let i = 0; i < n; i++) {
    const sx = src[i][0] - mx, sy = src[i][1] - my, tx = dst[i][0] - dx, ty = dst[i][1] - dy;
    num1 += sx * tx + sy * ty;
    num2 += sx * ty - sy * tx;
    den += sx * sx + sy * sy;
  }
  const a = num1 / den, b = num2 / den;
  return [a, b, dx - (a * mx - b * my), dy - (b * mx + a * my)];
}

// Warp img (RGBA) to a 112x112 aligned face, returns CHW Float32 (RGB, (v-127.5)/127.5).
export function alignFace(img, kps) {
  const [a, b, tx, ty] = similarity(kps);
  const det = a * a + b * b;
  const out = new Float32Array(3 * 112 * 112);
  const { width: W, height: H, data } = img;
  for (let y = 0; y < 112; y++) {
    for (let x = 0; x < 112; x++) {
      // inverse map output pixel -> source
      const ux = x - tx, uy = y - ty;
      const sx = (a * ux + b * uy) / det, sy = (-b * ux + a * uy) / det;
      const x0 = Math.floor(sx), y0 = Math.floor(sy), wx = sx - x0, wy = sy - y0;
      for (let c = 0; c < 3; c++) {
        const px = (xx, yy) => (xx < 0 || yy < 0 || xx >= W || yy >= H) ? 0 : data[(yy * W + xx) * 4 + c];
        const v = (px(x0, y0) * (1 - wx) + px(x0 + 1, y0) * wx) * (1 - wy) + (px(x0, y0 + 1) * (1 - wx) + px(x0 + 1, y0 + 1) * wx) * wy;
        out[c * 12544 + y * 112 + x] = (v - 127.5) / 127.5;
      }
    }
  }
  return out;
}

export async function embedFace(ort, session, img, kps) {
  const input = alignFace(img, kps);
  const out = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, 112, 112]) });
  const e = Float32Array.from(out[session.outputNames[0]].data);
  let norm = 0;
  for (const v of e) norm += v * v;
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < e.length; i++) e[i] /= norm;
  return e;
}
