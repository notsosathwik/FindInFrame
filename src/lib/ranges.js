// Timestamp / range engine: parsing, validation, exclusion, and sample-time generation.
export function parseTime(s) {
  s = String(s).trim();
  if (!s) return NaN;
  if (/^\d+(\.\d+)?$/.test(s)) return parseFloat(s);          // plain seconds
  const p = s.split(':').map(Number);
  if (p.length > 3 || p.some((x) => !Number.isFinite(x) || x < 0)) return NaN;
  return p.reduce((acc, v) => acc * 60 + v, 0);                // MM:SS or HH:MM:SS
}
export function fmtTime(t) {
  t = Math.max(0, Math.floor(t));
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
  return [h, m, s].map((v) => String(v).padStart(2, '0')).join(':');
}
// "00:10:00-00:20:00" per line (also accepts "to" and en dashes). Returns {ranges, errors}.
export function parseRanges(text, duration = Infinity) {
  const ranges = [], errors = [];
  text.split(/\n|;/).map((l) => l.trim()).filter(Boolean).forEach((line, i) => {
    const parts = line.split(/\s*(?:-|–|—|\bto\b)\s*/i);
    const a = parseTime(parts[0]), b = parts.length > 1 ? parseTime(parts[1]) : NaN;
    if (parts.length !== 2 || Number.isNaN(a) || Number.isNaN(b)) return errors.push(`Line ${i + 1}: "${line}" is not a valid range`);
    if (b <= a) return errors.push(`Line ${i + 1}: end must be after start`);
    ranges.push([Math.max(0, a), Math.min(b, duration)]);
  });
  return { ranges: merge(ranges.filter(([a, b]) => a < b)), errors };
}
// One timestamp per line or comma separated.
export function parseTimestamps(text) {
  const times = [], errors = [];
  text.split(/[\n,;]/).map((l) => l.trim()).filter(Boolean).forEach((tok) => {
    const t = parseTime(tok);
    Number.isNaN(t) ? errors.push(`"${tok}" is not a valid timestamp`) : times.push(t);
  });
  return { times, errors };
}
export function merge(ranges) {
  const r = ranges.map((x) => [...x]).sort((a, b) => a[0] - b[0]);
  const out = [];
  for (const x of r) {
    if (out.length && x[0] <= out[out.length - 1][1]) out[out.length - 1][1] = Math.max(out[out.length - 1][1], x[1]);
    else out.push(x);
  }
  return out;
}
export function subtract(ranges, excluded) {
  let out = merge(ranges);
  for (const [ea, eb] of merge(excluded)) {
    const next = [];
    for (const [a, b] of out) {
      if (eb <= a || ea >= b) next.push([a, b]);
      else { if (a < ea) next.push([a, ea]); if (eb < b) next.push([eb, b]); }
    }
    out = next;
  }
  return out;
}
export function aroundTimestamps(times, windowS, duration) {
  return merge(times.map((t) => [Math.max(0, t - windowS), Math.min(duration, t + windowS)]));
}
// Sample times (seconds) inside the ranges at `fps` samples per second.
export function sampleTimes(ranges, fps) {
  const step = 1 / fps, out = [];
  for (const [a, b] of ranges) for (let t = a; t < b; t += step) out.push(+t.toFixed(3));
  return out;
}
export function totalSeconds(ranges) { return ranges.reduce((s, [a, b]) => s + (b - a), 0); }
