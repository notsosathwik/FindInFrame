// Score a face embedding against a reference gallery: mean of the top-k cosine similarities.
export function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
export function score(emb, gallery, k = 5) {
  const sims = gallery.map((g) => dot(emb, g)).sort((x, y) => y - x);
  const kk = Math.min(k, sims.length);
  let s = 0;
  for (let i = 0; i < kk; i++) s += sims[i];
  return s / kk;
}
