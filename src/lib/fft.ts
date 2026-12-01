/**
 * Pure TypeScript Cooley-Tukey Radix-2 1D & 2D FFT / IFFT Engine
 * All transforms execute locally in the browser using Float32Array/Float64Array buffers.
 */

export type FilterType2D = 'none' | 'lowpass' | 'highpass' | 'bandpass' | 'notch';
export type FilterProfile = 'gaussian' | 'butterworth' | 'ideal';

export interface FilterParams2D {
  type: FilterType2D;
  profile: FilterProfile;
  cutoff: number; // radial frequency cutoff D0 (in frequency bins from DC)
  bandwidth: number; // band width W for bandpass / notch
  preserveDC: boolean; // keep DC (0,0) bin intact on high-pass / bandpass
}

interface TwiddleCacheEntry {
  bitRev: Uint32Array;
  cosTable: Float64Array;
  sinTable: Float64Array;
}

const twiddleCache = new Map<number, TwiddleCacheEntry>();

function getTwiddleTables(n: number): TwiddleCacheEntry {
  const existing = twiddleCache.get(n);
  if (existing) return existing;

  if ((n & (n - 1)) !== 0 || n < 2) {
    throw new Error(`FFT size must be a power of 2 >= 2 (got ${n})`);
  }

  const bits = Math.round(Math.log2(n));
  const bitRev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let rev = 0;
    let x = i;
    for (let b = 0; b < bits; b++) {
      rev = (rev << 1) | (x & 1);
      x >>= 1;
    }
    bitRev[i] = rev;
  }

  const half = n >> 1;
  const cosTable = new Float64Array(half);
  const sinTable = new Float64Array(half);
  for (let i = 0; i < half; i++) {
    const angle = (2 * Math.PI * i) / n;
    cosTable[i] = Math.cos(angle);
    sinTable[i] = Math.sin(angle);
  }

  const entry = { bitRev, cosTable, sinTable };
  twiddleCache.set(n, entry);
  return entry;
}

/**
 * In-place 1D Radix-2 Cooley-Tukey FFT / IFFT.
 * When invert=true, applies +2pi exponent and scales by 1/N.
 */
export function fft1d(
  re: Float32Array | Float64Array,
  im: Float32Array | Float64Array,
  invert = false
): void {
  const n = re.length;
  if (n <= 1) return;
  const { bitRev, cosTable, sinTable } = getTwiddleTables(n);

  // Bit-reversal permutation
  for (let i = 0; i < n; i++) {
    const j = bitRev[i];
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  const sign = invert ? 1 : -1;

  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const step = n / len;
    for (let i = 0; i < n; i += len) {
      let tableIdx = 0;
      for (let j = 0; j < half; j++) {
        const wr = cosTable[tableIdx];
        const wi = sign * sinTable[tableIdx];
        tableIdx += step;

        const evenIdx = i + j;
        const oddIdx = evenIdx + half;

        const or = re[oddIdx];
        const oi = im[oddIdx];
        const tr = wr * or - wi * oi;
        const ti = wr * oi + wi * or;

        re[oddIdx] = re[evenIdx] - tr;
        im[oddIdx] = im[evenIdx] - ti;
        re[evenIdx] += tr;
        im[evenIdx] += ti;
      }
    }
  }

  if (invert) {
    const invN = 1 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

/**
 * In-place separable 2D Radix-2 FFT / IFFT for width x height (powers of 2).
 */
export function fft2d(
  re: Float32Array,
  im: Float32Array,
  width: number,
  height: number,
  invert = false
): void {
  const rowRe = new Float32Array(width);
  const rowIm = new Float32Array(width);

  for (let y = 0; y < height; y++) {
    const offset = y * width;
    for (let x = 0; x < width; x++) {
      rowRe[x] = re[offset + x];
      rowIm[x] = im[offset + x];
    }
    fft1d(rowRe, rowIm, invert);
    for (let x = 0; x < width; x++) {
      re[offset + x] = rowRe[x];
      im[offset + x] = rowIm[x];
    }
  }

  const colRe = new Float32Array(height);
  const colIm = new Float32Array(height);

  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      const idx = y * width + x;
      colRe[y] = re[idx];
      colIm[y] = im[idx];
    }
    fft1d(colRe, colIm, invert);
    for (let y = 0; y < height; y++) {
      const idx = y * width + x;
      re[idx] = colRe[y];
      im[idx] = colIm[y];
    }
  }
}

/**
 * In-place quadrant swap (fftShift) for even width & height.
 * Involution: calling twice restores the original layout.
 */
export function fftShift2d(data: Float32Array, width: number, height: number): void {
  const halfW = width >> 1;
  const halfH = height >> 1;

  for (let y = 0; y < halfH; y++) {
    const rowTop = y * width;
    const rowBot = (y + halfH) * width;
    for (let x = 0; x < halfW; x++) {
      // Swap Q1 (top-left) <-> Q3 (bottom-right)
      const tl = rowTop + x;
      const br = rowBot + (x + halfW);
      const tmp1 = data[tl];
      data[tl] = data[br];
      data[br] = tmp1;

      // Swap Q2 (top-right) <-> Q4 (bottom-left)
      const tr = rowTop + (x + halfW);
      const bl = rowBot + x;
      const tmp2 = data[tr];
      data[tr] = data[bl];
      data[bl] = tmp2;
    }
  }
}

/**
 * Computes centered 2D frequency filter mask H(u,v) in [0, 1].
 */
export function buildFrequencyMask2D(
  width: number,
  height: number,
  params: FilterParams2D
): Float32Array {
  const mask = new Float32Array(width * height);
  if (params.type === 'none') {
    mask.fill(1);
    return mask;
  }

  const cx = width >> 1;
  const cy = height >> 1;
  const d0 = Math.max(1, params.cutoff);
  const bw = Math.max(2, params.bandwidth);
  const butterOrder = 2;

  for (let y = 0; y < height; y++) {
    const dy = y - cy;
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const dx = x - cx;
      const d = Math.hypot(dx, dy);
      let h = 1;

      if (params.type === 'lowpass') {
        if (params.profile === 'ideal') {
          h = d <= d0 ? 1 : 0;
        } else if (params.profile === 'butterworth') {
          h = 1 / (1 + Math.pow(d / d0, 2 * butterOrder));
        } else {
          h = Math.exp(-(d * d) / (2 * d0 * d0));
        }
      } else if (params.type === 'highpass') {
        if (params.profile === 'ideal') {
          h = d > d0 ? 1 : 0;
        } else if (params.profile === 'butterworth') {
          h = d === 0 ? 0 : 1 / (1 + Math.pow(d0 / d, 2 * butterOrder));
        } else {
          h = 1 - Math.exp(-(d * d) / (2 * d0 * d0));
        }
      } else if (params.type === 'bandpass') {
        const distFromBand = Math.abs(d - d0);
        const halfW = bw * 0.5;
        if (params.profile === 'ideal') {
          h = distFromBand <= halfW ? 1 : 0;
        } else if (params.profile === 'butterworth') {
          if (d === 0) {
            h = 0;
          } else {
            const ratio = (d * bw) / (d * d - d0 * d0 || 1e-6);
            // Band-pass = 1 - Band-reject
            const br = 1 / (1 + Math.pow(ratio, 2 * butterOrder));
            h = 1 - br;
          }
        } else {
          h = Math.exp(-Math.pow((d - d0) / halfW, 2) * 0.5);
        }
      } else if (params.type === 'notch') {
        const distFromBand = Math.abs(d - d0);
        const halfW = bw * 0.5;
        if (params.profile === 'ideal') {
          h = distFromBand <= halfW ? 0 : 1;
        } else if (params.profile === 'butterworth') {
          if (d === 0) {
            h = 1;
          } else {
            const ratio = (d * bw) / (d * d - d0 * d0 || 1e-6);
            h = 1 / (1 + Math.pow(ratio, 2 * butterOrder));
          }
        } else {
          h = 1 - Math.exp(-Math.pow((d - d0) / halfW, 2) * 0.5);
        }
      }

      mask[rowOff + x] = h;
    }
  }

  if (params.preserveDC && (params.type === 'highpass' || params.type === 'bandpass')) {
    mask[cy * width + cx] = 1;
  }

  return mask;
}

export interface RgbSpectra {
  width: number;
  height: number;
  reR: Float32Array;
  imR: Float32Array;
  reG: Float32Array;
  imG: Float32Array;
  reB: Float32Array;
  imB: Float32Array;
  totalEnergy: number;
}

/**
 * Computes centered 2D FFT spectra for all 3 RGB channels of an ImageData object.
 */
export function computeImageRgbSpectra(imageData: ImageData): RgbSpectra {
  const { width, height, data } = imageData;
  const n = width * height;
  const reR = new Float32Array(n);
  const imR = new Float32Array(n);
  const reG = new Float32Array(n);
  const imG = new Float32Array(n);
  const reB = new Float32Array(n);
  const imB = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const p = i * 4;
    reR[i] = data[p];
    reG[i] = data[p + 1];
    reB[i] = data[p + 2];
  }

  fft2d(reR, imR, width, height, false);
  fft2d(reG, imG, width, height, false);
  fft2d(reB, imB, width, height, false);

  fftShift2d(reR, width, height);
  fftShift2d(imR, width, height);
  fftShift2d(reG, width, height);
  fftShift2d(imG, width, height);
  fftShift2d(reB, width, height);
  fftShift2d(imB, width, height);

  let totalEnergy = 0;
  for (let i = 0; i < n; i++) {
    totalEnergy +=
      reR[i] * reR[i] +
      imR[i] * imR[i] +
      reG[i] * reG[i] +
      imG[i] * imG[i] +
      reB[i] * reB[i] +
      imB[i] * imB[i];
  }

  return { width, height, reR, imR, reG, imG, reB, imB, totalEnergy };
}

export interface ReconstructionResult {
  imageData: ImageData;
  retainedEnergyPct: number;
  rmse: number;
  filteredLogMag: Float32Array;
  maxLogMag: number;
}

/**
 * Applies a 2D frequency mask H(u,v) to cached centered RGB spectra,
 * runs 2D IFFT reconstruction, and returns reconstructed ImageData + metrics.
 */
export function reconstructFromSpectra(
  spectra: RgbSpectra,
  mask: Float32Array,
  params: FilterParams2D,
  originalData: Uint8ClampedArray
): ReconstructionResult {
  const { width, height, reR, imR, reG, imG, reB, imB, totalEnergy } = spectra;
  const n = width * height;

  const outReR = new Float32Array(n);
  const outImR = new Float32Array(n);
  const outReG = new Float32Array(n);
  const outImG = new Float32Array(n);
  const outReB = new Float32Array(n);
  const outImB = new Float32Array(n);
  const filteredLogMag = new Float32Array(n);

  let retainedEnergy = 0;
  let maxLogMag = 0;

  for (let i = 0; i < n; i++) {
    const m = mask[i];
    const rr = reR[i] * m;
    const ir = imR[i] * m;
    const rg = reG[i] * m;
    const ig = imG[i] * m;
    const rb = reB[i] * m;
    const ib = imB[i] * m;

    outReR[i] = rr;
    outImR[i] = ir;
    outReG[i] = rg;
    outImG[i] = ig;
    outReB[i] = rb;
    outImB[i] = ib;

    const power = rr * rr + ir * ir + rg * rg + ig * ig + rb * rb + ib * ib;
    retainedEnergy += power;

    // Luminance-weighted spectrum magnitude for visualization
    const lumRe = 0.299 * rr + 0.587 * rg + 0.114 * rb;
    const lumIm = 0.299 * ir + 0.587 * ig + 0.114 * ib;
    const logVal = Math.log1p(Math.hypot(lumRe, lumIm));
    filteredLogMag[i] = logVal;
    if (logVal > maxLogMag) maxLogMag = logVal;
  }

  fftShift2d(outReR, width, height);
  fftShift2d(outImR, width, height);
  fftShift2d(outReG, width, height);
  fftShift2d(outImG, width, height);
  fftShift2d(outReB, width, height);
  fftShift2d(outImB, width, height);

  fft2d(outReR, outImR, width, height, true);
  fft2d(outReG, outImG, width, height, true);
  fft2d(outReB, outImB, width, height, true);

  const outPixels = new Uint8ClampedArray(n * 4);
  const offsetDC =
    !params.preserveDC && (params.type === 'highpass' || params.type === 'bandpass') ? 128 : 0;

  let sqErr = 0;
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    const r = Math.max(0, Math.min(255, Math.round(outReR[i] + offsetDC)));
    const g = Math.max(0, Math.min(255, Math.round(outReG[i] + offsetDC)));
    const b = Math.max(0, Math.min(255, Math.round(outReB[i] + offsetDC)));
    outPixels[p] = r;
    outPixels[p + 1] = g;
    outPixels[p + 2] = b;
    outPixels[p + 3] = 255;

    const dr = r - originalData[p];
    const dg = g - originalData[p + 1];
    const db = b - originalData[p + 2];
    sqErr += (dr * dr + dg * dg + db * db) / 3;
  }

  return {
    imageData: new ImageData(outPixels, width, height),
    retainedEnergyPct: totalEnergy > 0 ? (retainedEnergy / totalEnergy) * 100 : 100,
    rmse: Math.sqrt(sqErr / n),
    filteredLogMag,
    maxLogMag,
  };
}

/**
 * Renders centered 2D log-magnitude spectrum into RGBA ImageData.
 */
export function renderSpectrumImageData(
  logMag: Float32Array,
  maxLogMag: number,
  width: number,
  height: number,
  colormap: 'thermal' | 'grayscale',
  maskOverlay?: Float32Array
): ImageData {
  const n = width * height;
  const out = new Uint8ClampedArray(n * 4);
  const invMax = maxLogMag > 1e-6 ? 1 / maxLogMag : 1;

  for (let i = 0; i < n; i++) {
    const norm = Math.min(1, Math.max(0, Math.pow(logMag[i] * invMax, 0.85)));
    const p = i * 4;
    let r = 0;
    let g = 0;
    let b = 0;

    if (colormap === 'grayscale') {
      const v = Math.round(norm * 255);
      r = v;
      g = v;
      b = v;
    } else {
      // Precision obsidian -> cobalt -> cyan -> amber -> white ramp
      if (norm < 0.25) {
        const t = norm / 0.25;
        r = Math.round(8 + t * 12);
        g = Math.round(13 + t * 42);
        b = Math.round(24 + t * 96);
      } else if (norm < 0.55) {
        const t = (norm - 0.25) / 0.3;
        r = Math.round(20 - t * 12);
        g = Math.round(55 + t * 125);
        b = Math.round(120 + t * 95);
      } else if (norm < 0.82) {
        const t = (norm - 0.55) / 0.27;
        r = Math.round(8 + t * 237);
        g = Math.round(180 - t * 20);
        b = Math.round(215 - t * 175);
      } else {
        const t = (norm - 0.82) / 0.18;
        r = Math.round(245 + t * 10);
        g = Math.round(160 + t * 95);
        b = Math.round(40 + t * 215);
      }
    }

    // Subtle dimming outside passband when maskOverlay is supplied
    if (maskOverlay) {
      const m = maskOverlay[i];
      const dim = 0.28 + 0.72 * m;
      r = Math.round(r * dim);
      g = Math.round(g * dim);
      b = Math.round(b * dim);
    }

    out[p] = r;
    out[p + 1] = g;
    out[p + 2] = b;
    out[p + 3] = 255;
  }

  return new ImageData(out, width, height);
}
