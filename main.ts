// PNG squeezer: lossless re-encode of 1280x720 RGBA screenshots.
// Colour-type reduction (palette / grey / grey+alpha / RGB / RGBA, tRNS keys),
// per-row filter search by zero-order entropy, and a strong DEFLATE encoder:
// lazy greedy LZ77 with hash chains plus two Huffman-cost passes, dynamic
// blocks split on row boundaries. Fixed work budget only: no clock, no
// environment, no randomness. Node stdlib only.
import { inflateSync, deflateSync } from 'node:zlib';
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FILTER_MODE = 'entropy'; // per-row heuristic used by the 'entropy' candidate
const MAX_CHAIN = 1024;
let curChain = MAX_CHAIN;
const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const BLOCK_TARGET = 524288; // filtered bytes per deflate block (row aligned)
const W = 1280;
const H = 720;

// ---------------------------------------------------------------- CRC / Adler
const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();
function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
function adler32(bytes) {
  let a = 1, b = 0;
  const n = bytes.length;
  let i = 0;
  while (i < n) {
    const end = Math.min(n, i + 5552);
    for (; i < end; i++) { a += bytes[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---------------------------------------------------------------- PNG decode
const CHAN = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
function paeth(a, b, c) {
  const p = a + b - c;
  let pa = p - a; if (pa < 0) pa = -pa;
  let pb = p - b; if (pb < 0) pb = -pb;
  let pc = p - c; if (pc < 0) pc = -pc;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function decodePng(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let width = 0, height = 0, colourType = 0;
  let palette = null, trns = null;
  const idat = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      width = view.getUint32(at - 12 - len + 0); // placeholder, replaced below
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0); height = dv.getUint32(4); colourType = data[9];
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
  }
  const bpp = CHAN[colourType];
  const stride = width * bpp;
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3]; lut[e * 4 + 1] = palette[e * 3 + 1]; lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i] * 4;
      rgba[d] = lut[e]; rgba[d + 1] = lut[e + 1]; rgba[d + 2] = lut[e + 2]; rgba[d + 3] = lut[e + 3];
    }
  }
  return { rgba, width, height };
}

// ---------------------------------------------------------------- Analysis
function analyse(rgba) {
  const n = rgba.length >>> 2;
  let opaque = true, grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const r = rgba[d], g = rgba[d + 1], b = rgba[d + 2], a = rgba[d + 3];
    if (a !== 255) opaque = false;
    if (r !== g || r !== b) grey = false;
    if (!many) {
      const key = ((r << 24) | (g << 16) | (b << 8) | a) >>> 0;
      const k = counts.get(key);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(key, 1);
      } else counts.set(key, k + 1);
    }
  }
  let colours = null;
  if (!many) {
    colours = [];
    for (const [key, count] of counts) {
      colours.push({ key, count, r: (key >>> 24) & 255, g: (key >>> 16) & 255, b: (key >>> 8) & 255, a: key & 255 });
    }
  }
  return { opaque, grey, colours };
}

function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}

function paletteForm(rgba, colours, order) {
  const lum = (c) => 299 * c.r + 587 * c.g + 114 * c.b;
  const entries = [...colours].sort((x, y) => {
    const ta = x.a === 255 ? 1 : 0, tb = y.a === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return lum(x) - lum(y) || x.key - y.key;
    return y.count - x.count || x.key - y.key;
  });
  const index = new Map(entries.map((c, i) => [c.key, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r; plte[i * 3 + 1] = c.g; plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const key = ((rgba[d] << 24) | (rgba[d + 1] << 16) | (rgba[d + 2] << 8) | rgba[d + 3]) >>> 0;
    indices[i] = index.get(key);
  }
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    forms.push(paletteForm(rgba, colours, 'count'));
    forms.push(paletteForm(rgba, colours, 'luminance'));
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct, trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns });
  return forms;
}

// ---------------------------------------------------------------- Filters
const LOG2 = (() => { const t = new Float64Array(5121); for (let i = 1; i <= 5120; i++) t[i] = Math.log2(i); return t; })();

function filterRowInto(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) { out.set(cur); return; }
  if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
    return;
  }
  if (type === 2) {
    if (prev === null) { out.set(cur); return; }
    for (let i = 0; i < n; i++) out[i] = cur[i] - prev[i];
    return;
  }
  if (type === 3) {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      out[i] = cur[i] - ((a + b) >> 1);
    }
    return;
  }
  for (let i = 0; i < n; i++) {
    const a = i >= bpp ? cur[i - bpp] : 0;
    const b = prev === null ? 0 : prev[i];
    const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
    out[i] = cur[i] - paeth(a, b, c);
  }
}

// Filter every row: 'fixed0' (every row unfiltered), 'entropy' (per-row
// zero-order entropy of the filtered row), or 'brute' (per row, the filter
// whose zlib level-4 stream after the previous 32 KiB of chosen rows is
// smallest — the scale compressor's brute-force choice, deterministic).
function filterImage(samples, width, height, bpp, mode) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  if (mode === 'fixed0' || typeof mode === 'number') {
    const ft = mode === 'fixed0' ? 0 : mode;
    for (let y = 0; y < height; y++) {
      const at = y * (stride + 1);
      const cur = samples.subarray(y * stride, (y + 1) * stride);
      const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
      raw[at] = ft;
      filterRowInto(ft, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
    }
    return raw;
  }
  const trials = [];
  for (let t = 0; t < 5; t++) {
    const row = new Uint8Array(stride + 1);
    row[0] = t;
    trials.push(row);
  }
  const hist = new Uint32Array(256);
  const pairSeen = new Uint32Array(65536);
  let pairStamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (mode === 'brute') {
      const before = raw.subarray(Math.max(0, at - 32768), at);
      let bestType = 0, bestSize = Infinity;
      for (let t = 0; t < 5; t++) {
        const row = trials[t];
        filterRowInto(t, cur, prev, bpp, row.subarray(1));
        const size = before.length === 0
          ? deflateSync(row, { level: 4, memLevel: 9 }).length
          : deflateSync(row, { level: 4, memLevel: 9, dictionary: before }).length;
        if (size < bestSize) { bestSize = size; bestType = t; }
      }
      raw.set(trials[bestType], at);
      continue;
    }
    let bestType = 0, bestEnt = Infinity, bestSum = Infinity, bestPairs = Infinity;
    for (let t = 0; t < 5; t++) {
      const row = trials[t].subarray(1);
      filterRowInto(t, cur, prev, bpp, row);
      hist.fill(0);
      let sum = 0;
      for (let i = 0; i < stride; i++) {
        const v = row[i];
        hist[v]++;
        sum += v < 128 ? v : 256 - v;
      }
      if (mode === 'minsum') {
        if (sum < bestSum) { bestSum = sum; bestType = t; }
      } else if (mode === 'pairs') {
        let np = 0;
        pairStamp++;
        for (let i = 1; i < stride; i++) {
          const pair = (row[i - 1] << 8) | row[i];
          if (pairSeen[pair] !== pairStamp) { pairSeen[pair] = pairStamp; np++; }
        }
        if (np < bestPairs) { bestPairs = np; bestType = t; }
      } else {
        let ent = 0;
        for (let v = 0; v < 256; v++) {
          const c = hist[v];
          if (c) ent += c * LOG2[c];
        }
        ent = stride * LOG2[stride] - ent;
        if (ent < bestEnt - 1e-9 || (ent <= bestEnt + 1e-9 && sum < bestSum)) {
          bestEnt = ent; bestSum = sum; bestType = t;
        }
      }
    }
    raw[at] = bestType;
    raw.set(trials[bestType].subarray(1), at + 1);
  }
  return raw;
}

// ---------------------------------------------------------------- DEFLATE tables
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const LEN_CODE_BY_LEN = new Uint8Array(259);
const LEN_EXTRA_BY_LEN = new Uint8Array(259);
for (let l = 3; l <= 258; l++) {
  let c = 0;
  while (c < 28 && LEN_BASE[c + 1] <= l) c++;
  LEN_CODE_BY_LEN[l] = c;
  LEN_EXTRA_BY_LEN[l] = LEN_EXTRA[c];
}
const DIST_CODE_BY_DIST = new Uint8Array(32769);
const DIST_EXTRA_BY_DIST = new Uint8Array(32769);
for (let d = 1; d <= 32768; d++) {
  let c = 0;
  while (c < 29 && DIST_BASE[c + 1] <= d) c++;
  DIST_CODE_BY_DIST[d] = c;
  DIST_EXTRA_BY_DIST[d] = DIST_EXTRA[c];
}
const FIXED_LIT_LEN = new Uint8Array(288);
for (let s = 0; s < 288; s++) FIXED_LIT_LEN[s] = s < 144 ? 8 : s < 256 ? 9 : s < 280 ? 7 : 8;
const FIXED_DIST_LEN = new Uint8Array(30).fill(5);

// ---------------------------------------------------------------- Huffman lengths (length-limited, zlib-style overflow fix)
function buildLengths(freq, maxBits) {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const syms = [];
  for (let s = 0; s < n; s++) if (freq[s] > 0) syms.push(s);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) { lengths[syms[0]] = 1; return lengths; }
  const m = syms.length;
  // Binary heap of node indices. Leaves 0..m-1, internal nodes m...
  const nodeFreq = [];
  const nodeMin = [];
  const nodeLeft = [];
  const nodeRight = [];
  for (let i = 0; i < m; i++) { nodeFreq.push(freq[syms[i]]); nodeMin.push(syms[i]); nodeLeft.push(-1); nodeRight.push(-1); }
  const heap = [];
  const less = (a, b) => nodeFreq[a] !== nodeFreq[b] ? nodeFreq[a] < nodeFreq[b] : nodeMin[a] !== nodeMin[b] ? nodeMin[a] < nodeMin[b] : a < b;
  const heapPush = (x) => {
    heap.push(x);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (less(heap[i], heap[p])) { const t = heap[i]; heap[i] = heap[p]; heap[p] = t; i = p; } else break;
    }
  };
  const heapPop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1, r = l + 1;
        let s = i;
        if (l < heap.length && less(heap[l], heap[s])) s = l;
        if (r < heap.length && less(heap[r], heap[s])) s = r;
        if (s === i) break;
        const t = heap[i]; heap[i] = heap[s]; heap[s] = t; i = s;
      }
    }
    return top;
  };
  for (let i = 0; i < m; i++) heapPush(i);
  let next = m;
  while (heap.length > 1) {
    const a = heapPop(), b = heapPop();
    nodeFreq.push(nodeFreq[a] + nodeFreq[b]);
    nodeMin.push(Math.min(nodeMin[a], nodeMin[b]));
    nodeLeft.push(a); nodeRight.push(b);
    heapPush(next++);
  }
  const root = heap[0];
  const depth = new Int32Array(next);
  const stack = [root];
  depth[root] = 0;
  let maxDepth = 0;
  while (stack.length) {
    const x = stack.pop();
    const d = depth[x];
    if (d > maxDepth) maxDepth = d;
    const l = nodeLeft[x], r = nodeRight[x];
    if (l >= 0) { depth[l] = d + 1; depth[r] = d + 1; stack.push(l); stack.push(r); }
  }
  if (maxDepth <= maxBits) {
    for (let i = 0; i < m; i++) lengths[syms[i]] = depth[i];
    return lengths;
  }
  // Clamp + zlib overflow adjustment.
  const blCount = new Int32Array(maxBits + 1);
  let overflow = 0;
  const clamped = new Int32Array(m);
  for (let i = 0; i < m; i++) {
    let d = depth[i];
    if (d > maxBits) { d = maxBits; overflow++; }
    clamped[i] = d;
    blCount[d]++;
  }
  while (overflow > 0) {
    let bits = maxBits - 1;
    while (bits > 0 && blCount[bits] === 0) bits--;
    if (bits === 0) return null;
    blCount[bits]--;
    blCount[bits + 1] += 2;
    blCount[maxBits]--;
    overflow -= 2;
  }
  const order = syms.map((s, i) => i).sort((a, b) => freq[syms[a]] - freq[syms[b]] || syms[a] - syms[b]);
  let idx = 0;
  for (let bits = maxBits; bits >= 1; bits--) {
    const cnt = blCount[bits];
    for (let k = 0; k < cnt; k++) lengths[syms[order[idx++]]] = bits;
  }
  if (idx !== m) return null;
  return lengths;
}


// A code is shippable unless oversubscribed or incomplete with >=2 symbols:
// a single code of length 1 is the exception zlib's inflate accepts (a
// one-distance block occurs in practice). Oversubscription (Kraft sum over
// full) is what made one mixed-chain variant emit an unreadable PNG.
function lengthsComplete(lengths, maxBits) {
  let n = 0, sum = 0;
  for (let i = 0; i < lengths.length; i++) if (lengths[i]) { n++; sum += 1 << (maxBits - lengths[i]); }
  if (n === 0) return false;
  if (n === 1) return true;
  return sum === (1 << maxBits);
}

function makeRevCodes(lengths) {
  const n = lengths.length;
  const blCount = new Int32Array(16);
  for (let s = 0; s < n; s++) if (lengths[s]) blCount[lengths[s]]++;
  const nextCode = new Int32Array(16);
  let code = 0;
  for (let bits = 1; bits <= 15; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const rev = new Int32Array(n);
  for (let s = 0; s < n; s++) {
    const len = lengths[s];
    if (!len) continue;
    let c = nextCode[len]++;
    let r = 0;
    for (let k = 0; k < len; k++) { r = (r << 1) | (c & 1); c >>= 1; }
    rev[s] = r;
  }
  return rev;
}

// ---------------------------------------------------------------- Strong DEFLATE
let fmLen = 0, fmDist = 0;

function deflateStrong(data, stride) {
  const rowsPerBlock = Math.max(1, Math.floor(BLOCK_TARGET / (stride + 1)));
  const blockRows = rowsPerBlock;
  const maxBlockLen = blockRows * (stride + 1);
  const head = new Int32Array(HASH_SIZE);
  const prev = new Int32Array(maxBlockLen);
  const opSym = new Int32Array(maxBlockLen + 64);
  const opExtra = new Int32Array(maxBlockLen + 64);
  const opDistSym = new Int32Array(maxBlockLen + 64);
  const opDistExtra = new Int32Array(maxBlockLen + 64);
  const freqL = new Uint32Array(288);
  const freqD = new Uint32Array(30);

  // Bit writer over the whole zlib stream.
  let out = new Uint8Array(data.length + 4096);
  let pos = 0;
  let bb = 0, bc = 0;
  const ensure = (need) => {
    if (pos + need >= out.length) {
      const nu = new Uint8Array(Math.max(out.length * 2, pos + need + 1024));
      nu.set(out.subarray(0, pos));
      out = nu;
    }
  };
  const putBits = (val, n) => {
    bb += val * (1 << bc);
    bc += n;
    while (bc >= 8) {
      ensure(1);
      out[pos++] = bb & 255;
      bb = Math.floor(bb / 256);
      bc -= 8;
    }
  };
  const alignByte = () => {
    if (bc > 0) { ensure(1); out[pos++] = bb & 255; bb = 0; bc = 0; }
  };
  out[pos++] = 0x78; out[pos++] = 0xda;

  const nBlocks = Math.ceil(data.length / maxBlockLen);
  for (let bi = 0; bi < nBlocks; bi++) {
    const bs = bi * maxBlockLen;
    const be = Math.min(data.length, bs + maxBlockLen);
    const bfinal = bi === nBlocks - 1 ? 1 : 0;
    head.fill(-1);

    const findMatch = (p) => {
      fmLen = 0; fmDist = 0;
      if (p + 2 >= be) return;
      const v = (data[p] << 16) | (data[p + 1] << 8) | data[p + 2];
      const h = Math.imul(v, 0x9e3779b1) >>> 17;
      let cand = head[h];
      const maxPossible = Math.min(258, be - p);
      const limit = Math.max(bs, p - 32768);
      let chain = 0;
      while (cand >= limit && chain < curChain) {
        chain++;
        if (fmLen === 0 || data[cand + fmLen] === data[p + fmLen]) {
          let len = 0;
          while (len < maxPossible && data[cand + len] === data[p + len]) len++;
          if (len > fmLen) {
            fmLen = len; fmDist = p - cand;
            if (len >= maxPossible) break;
          }
        }
        cand = prev[cand - bs];
      }
    };

    const parse = (litLen, lenLen, distLen, chainLimit) => {
      curChain = chainLimit === undefined ? MAX_CHAIN : chainLimit;
      head.fill(-1);
      freqL.fill(0); freqD.fill(0);
      let oc = 0;
      let ins = bs;
      const insertUpTo = (p) => {
        while (ins <= p) {
          if (ins + 2 < be) {
            const q = ins;
            const v = (data[q] << 16) | (data[q + 1] << 8) | data[q + 2];
            const h = Math.imul(v, 0x9e3779b1) >>> 17;
            prev[q - bs] = head[h];
            head[h] = q;
          }
          ins++;
        }
      };
      let i = bs;
      while (i < be) {
        insertUpTo(i - 1);
        let len1 = 0, dist1 = 0;
        if (i + 2 < be) { findMatch(i); len1 = fmLen; dist1 = fmDist; }
        let done = false;
        if (len1 >= 3) {
          let accept = true;
          if (len1 < 258 && i + 1 < be) {
            insertUpTo(i);
            let len2 = 0;
            if (i + 3 < be) { findMatch(i + 1); len2 = fmLen; }
            if (len2 > len1) accept = false;
          }
          if (accept) {
            const lc = LEN_CODE_BY_LEN[len1];
            const dc = DIST_CODE_BY_DIST[dist1];
            const matchBits = lenLen[257 + lc] + LEN_EXTRA_BY_LEN[len1] + distLen[dc] + DIST_EXTRA_BY_DIST[dist1];
            let litBits = 0;
            for (let k = 0; k < len1; k++) litBits += litLen[data[i + k]];
            if (matchBits < litBits) {
              opSym[oc] = 257 + lc;
              opExtra[oc] = len1 - LEN_BASE[lc];
              opDistSym[oc] = dc;
              opDistExtra[oc] = dist1 - DIST_BASE[dc];
              oc++;
              freqL[257 + lc]++; freqD[dc]++;
              insertUpTo(i + len1 - 1);
              i += len1;
              done = true;
            }
          }
        }
        if (!done) {
          const b = data[i];
          opSym[oc] = b; opExtra[oc] = 0; opDistSym[oc] = -1; opDistExtra[oc] = 0;
          oc++;
          freqL[b]++;
          i++;
        }
      }
      freqL[256]++;
      return oc;
    };

    // Pass 1 with fixed costs.
    const oc1 = parse(FIXED_LIT_LEN, FIXED_LIT_LEN, FIXED_DIST_LEN);
    const litLen1 = buildLengths(freqL, 15);
    const distLen1 = buildLengths(freqD, 15);
    let oc, litLen, distLen;
    if (litLen1 === null || distLen1 === null) {
      oc = oc1; litLen = FIXED_LIT_LEN; distLen = FIXED_DIST_LEN;
      // Re-parse not possible with null lengths; ops in opSym are from pass 1.
      // freqL/freqD currently hold pass-1 frequencies; keep ops as-is.
    } else {
      oc = parse(litLen1, litLen1, distLen1);
      litLen = buildLengths(freqL, 15);
      distLen = buildLengths(freqD, 15);
      if (litLen === null || distLen === null) { litLen = litLen1; distLen = distLen1; }
      // Pass 3: re-parse with pass-2 costs, rebuild lengths from pass-3 freqs.
      const litLen2 = litLen, distLen2 = distLen;
      const oc3 = parse(litLen2, litLen2, distLen2, 8192);
      const litLen3 = buildLengths(freqL, 15);
      const distLen3 = buildLengths(freqD, 15);
      if (litLen3 !== null && distLen3 !== null) { oc = oc3; litLen = litLen3; distLen = distLen3; }
      else { oc = parse(litLen2, litLen2, distLen2, 8192); litLen = litLen2; distLen = distLen2; }
    }
    // If pass 2 was skipped (oc1 path), litLen/distLen are fixed; ops are pass-1 ops.
    // If pass 2 ran, ops are pass-2 ops and litLen/distLen are built from pass-2 freqs.

    // Bit-cost accounting for the block's ops.
    let fixedBits = 3;
    let dynBits = 3;
    let hasDist = false;
    for (let d = 0; d < 30; d++) if (freqD[d] > 0) { hasDist = true; break; }
    for (let k = 0; k < oc; k++) {
      const s = opSym[k];
      fixedBits += FIXED_LIT_LEN[s];
      dynBits += litLen[s];
      if (s > 256) {
        const lc = s - 257;
        fixedBits += LEN_EXTRA[lc] + FIXED_DIST_LEN[opDistSym[k]] + DIST_EXTRA[opDistSym[k]];
        dynBits += LEN_EXTRA[lc] + distLen[opDistSym[k]] + DIST_EXTRA[opDistSym[k]];
      }
    }
    fixedBits += FIXED_LIT_LEN[256];
    dynBits += litLen[256];

    // Dynamic header cost (only if a dynamic block is well-defined).
    let dynTotal = Infinity;
    let dynInfo = null;
    if (hasDist && litLen !== FIXED_LIT_LEN && lengthsComplete(litLen, 15) && lengthsComplete(distLen, 15)) {
      let hlit = 257;
      for (let s = 287; s >= 257; s--) if (litLen[s] > 0) { hlit = s + 1; break; }
      let hdist = 1;
      for (let s = 29; s >= 0; s--) if (distLen[s] > 0) { hdist = s + 1; break; }
      const allLen = new Uint8Array(hlit + hdist);
      allLen.set(litLen.subarray(0, hlit), 0);
      allLen.set(distLen.subarray(0, hdist), hlit);
      // RLE the code lengths.
      const clSym = [], clExtra = [], clExtraBits = [];
      let ii = 0;
      const totalLen = hlit + hdist;
      while (ii < totalLen) {
        const len = allLen[ii];
        let run = 1;
        while (ii + run < totalLen && allLen[ii + run] === len) run++;
        let rem = run;
        if (len === 0) {
          while (rem >= 11) { const take = Math.min(rem, 138); clSym.push(18); clExtra.push(take - 11); clExtraBits.push(7); rem -= take; }
          if (rem >= 3) { clSym.push(17); clExtra.push(rem - 3); clExtraBits.push(3); rem = 0; }
          while (rem > 0) { clSym.push(0); clExtra.push(0); clExtraBits.push(0); rem--; }
        } else {
          clSym.push(len); clExtra.push(0); clExtraBits.push(0); rem--;
          while (rem >= 3) { const take = Math.min(rem, 6); clSym.push(16); clExtra.push(take - 3); clExtraBits.push(2); rem -= take; }
          while (rem > 0) { clSym.push(len); clExtra.push(0); clExtraBits.push(0); rem--; }
        }
        ii += run;
      }
      const clFreq = new Uint32Array(19);
      for (const s of clSym) clFreq[s]++;
      const clLen = buildLengths(clFreq, 7);
      if (clLen !== null && lengthsComplete(clLen, 7)) {
        const ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
        let hclen = 4;
        for (let k = 18; k >= 4; k--) if (clLen[ORDER[k]] > 0) { hclen = k + 1; break; }
        let headerBits = 5 + 5 + 4 + 3 * hclen;
        for (let k = 0; k < clSym.length; k++) headerBits += clLen[clSym[k]] + clExtraBits[k];
        dynTotal = dynBits + headerBits;
        dynInfo = { hlit, hdist, hclen, clLen, clSym, clExtra, clExtraBits, order: ORDER };
      }
    }
    // Stored size: align current stream to a byte, then 5 + block bytes.
    // Current bit position in the stream = pos*8 + bc (bb holds bc pending bits).
    const curBits = pos * 8 + bc;
    // Bytes after alignment + 5 + len, in bits from curBits:
    const storedTotalBits = (Math.ceil(curBits / 8) * 8 - curBits) + 40 + (be - bs) * 8;

    if (storedTotalBits < fixedBits && storedTotalBits < dynTotal) {
      putBits(bfinal, 1); putBits(0, 2); alignByte();
      const len = be - bs;
      ensure(5 + len);
      out[pos++] = len & 255; out[pos++] = len >>> 8;
      out[pos++] = (~len) & 255; out[pos++] = ((~len) >>> 8) & 255;
      out.set(data.subarray(bs, be), pos); pos += len;
      continue;
    }
    const useDyn = dynTotal < fixedBits;
    const useLitLen = useDyn ? litLen : FIXED_LIT_LEN;
    const useDistLen = useDyn ? distLen : FIXED_DIST_LEN;
    const revLit = makeRevCodes(useLitLen);
    const revDist = makeRevCodes(useDistLen);
    putBits(bfinal, 1);
    if (useDyn) {
      putBits(2, 2);
      putBits(dynInfo.hlit - 257, 5);
      putBits(dynInfo.hdist - 1, 5);
      putBits(dynInfo.hclen - 4, 4);
      for (let k = 0; k < dynInfo.hclen; k++) putBits(dynInfo.clLen[dynInfo.order[k]], 3);
      const clRev = makeRevCodes(dynInfo.clLen);
      for (let k = 0; k < dynInfo.clSym.length; k++) {
        const s = dynInfo.clSym[k];
        putBits(clRev[s], dynInfo.clLen[s]);
        if (dynInfo.clExtraBits[k]) putBits(dynInfo.clExtra[k], dynInfo.clExtraBits[k]);
      }
    } else {
      putBits(1, 2);
    }
    for (let k = 0; k < oc; k++) {
      const s = opSym[k];
      putBits(revLit[s], useLitLen[s]);
      if (s > 256) {
        const lc = s - 257;
        if (LEN_EXTRA[lc]) putBits(opExtra[k], LEN_EXTRA[lc]);
        const ds = opDistSym[k];
        putBits(revDist[ds], useDistLen[ds]);
        if (DIST_EXTRA[ds]) putBits(opDistExtra[k], DIST_EXTRA[ds]);
      }
    }
    putBits(revLit[256], useLitLen[256]);
  }
  alignByte();
  const ad = adler32(data);
  ensure(4);
  out[pos++] = (ad >>> 24) & 255; out[pos++] = (ad >>> 16) & 255; out[pos++] = (ad >>> 8) & 255; out[pos++] = ad & 255;
  return out.subarray(0, pos);
}

// ---------------------------------------------------------------- PNG assembly
function pngOf(chunks) {
  let size = 8;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set([137, 80, 78, 71, 13, 10, 26, 10], 0);
  let at = 8;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out[at + 4] = type.charCodeAt(0); out[at + 5] = type.charCodeAt(1);
    out[at + 6] = type.charCodeAt(2); out[at + 7] = type.charCodeAt(3);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

function encodeImage(rgba, width, height) {
  const forms = formsOf(rgba);
  let best = null;
  for (let fi = 0; fi < forms.length; fi++) {
    const form = forms[fi];
    const chunks = (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
    // Palette-by-count (first form when colours exist) uses fixed filter 0
    // only: its indices are ordered by frequency, so filtering adds noise.
    // Every other form is screened as brute-force, unfiltered, and entropy
    // per-row choice, weighed by zlib level 6 like the scale compressor.
    const modes = (form.colourType === 3 && fi === 0 && forms.length > 1) ? ['fixed0'] : ['brute', 'fixed0', 'entropy', 'pairs', 'minsum'];
    for (const mode of modes) {
      const filtered = filterImage(form.samples, width, height, form.bpp, mode);
      const z6 = deflateSync(filtered, { level: 6 });
      const screened = z6.length + chunks;
      if (best === null || screened < best.screened) best = { form, filtered, screened, z6 };
    }
  }
  const strong = deflateStrong(best.filtered, best.form.bpp);
  // The strong deflate sometimes loses to zlib level 6 on a whole stream
  // (seen in diagnostics); keep whichever stream is smaller, at no extra cost.
  const zlib = strong.length <= best.z6.length ? strong : best.z6;
  const chunks = [['IHDR', ihdrOf(width, height, best.form.colourType)]];
  if (best.form.plte !== null) chunks.push(['PLTE', best.form.plte]);
  if (best.form.trns !== null) chunks.push(['tRNS', best.form.trns]);
  chunks.push(['IDAT', zlib]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// ---------------------------------------------------------------- Main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const ent of readdirSync(I, { withFileTypes: true }).sort((a, b) => a.name < b.name ? -1 : 1)) {
  if (!ent.isDirectory()) continue;
  const id = ent.name;
  const input = new Uint8Array(readFileSync(join(I, id, 'image.png')));
  const { rgba, width, height } = decodePng(input);
  const png = encodeImage(rgba, width, height);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), png);
}
