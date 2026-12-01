import { fft1d } from './fft';

export type AudioFilterMode =
  | 'none'
  | 'speech-bands'
  | 'lowpass'
  | 'highpass'
  | 'bandpass'
  | 'bandstop';

export interface AudioFilterParams {
  mode: AudioFilterMode;
  cutoffHz: number;
  centerHz: number;
  bandwidthHz: number;
  transitionHz: number;
  keepFundamental: boolean; // 80 - 350 Hz (vocal pitch)
  keepFormants: boolean; // 350 - 2000 Hz (vowel body & intelligibility)
  keepConsonants: boolean; // 2000 - 6500 Hz (consonants & sibilance)
}

export interface FrequencyPeak {
  frequencyHz: number;
  magnitude: number;
  normalizedAmp: number;
  db: number;
  energyPct: number;
}

export interface CachedAudioSpectrum {
  n: number;
  sampleRate: number;
  originalLength: number;
  re: Float64Array;
  im: Float64Array;
  magnitudes: Float32Array;
  maxMag: number;
  totalEnergy: number;
  peaks: FrequencyPeak[];
}

export interface AudioReconstructionResult {
  samples: Float32Array;
  magnitudes: Float32Array;
  maskCurve: Float32Array;
  retainedEnergyPct: number;
  peaks: FrequencyPeak[];
  processingMs: number;
}

function nextPow2(v: number): number {
  let p = 1;
  while (p < v) p <<= 1;
  return p;
}

/**
 * Smooth raised-cosine step from 1 -> 0 across [cutoff - w/2, cutoff + w/2].
 */
function smoothLowPass(freq: number, cutoff: number, transition: number): number {
  const halfT = Math.max(2, transition * 0.5);
  if (freq <= cutoff - halfT) return 1;
  if (freq >= cutoff + halfT) return 0;
  const t = (freq - (cutoff - halfT)) / (2 * halfT);
  return 0.5 * (1 + Math.cos(Math.PI * t));
}

export function evaluateAudioMaskAtFreq(freqHz: number, params: AudioFilterParams): number {
  const tw = Math.max(8, params.transitionHz);

  switch (params.mode) {
    case 'none':
      return 1;
    case 'lowpass':
      return smoothLowPass(freqHz, params.cutoffHz, tw);
    case 'highpass':
      return 1 - smoothLowPass(freqHz, params.cutoffHz, tw);
    case 'bandpass': {
      const halfBw = Math.max(10, params.bandwidthHz * 0.5);
      const lowEdge = smoothLowPass(freqHz, params.centerHz + halfBw, tw);
      const highEdge = 1 - smoothLowPass(freqHz, Math.max(0, params.centerHz - halfBw), tw);
      return lowEdge * highEdge;
    }
    case 'bandstop': {
      const halfBw = Math.max(10, params.bandwidthHz * 0.5);
      const lowEdge = smoothLowPass(freqHz, params.centerHz + halfBw, tw);
      const highEdge = 1 - smoothLowPass(freqHz, Math.max(0, params.centerHz - halfBw), tw);
      return 1 - lowEdge * highEdge;
    }
    case 'speech-bands': {
      let gain = 0;
      const bands: Array<{ lo: number; hi: number; active: boolean }> = [
        { lo: 60, hi: 350, active: params.keepFundamental },
        { lo: 350, hi: 2000, active: params.keepFormants },
        { lo: 2000, hi: 8000, active: params.keepConsonants },
      ];
      for (const b of bands) {
        if (!b.active) continue;
        const loPass = 1 - smoothLowPass(freqHz, b.lo, 45);
        const hiPass = smoothLowPass(freqHz, b.hi, 80);
        gain = Math.max(gain, loPass * hiPass);
      }
      return gain;
    }
  }
}

export function detectSpectrumPeaks(
  magnitudes: Float32Array,
  sampleRate: number,
  fftSize: number,
  maxSearchHz = 5000
): FrequencyPeak[] {
  const halfBins = fftSize >> 1;
  const binRes = sampleRate / fftSize;
  const maxBin = Math.min(halfBins - 2, Math.floor(maxSearchHz / binRes));

  let globalMax = 0;
  let totalEnergy = 0;
  for (let k = 1; k <= maxBin; k++) {
    const m = magnitudes[k];
    if (m > globalMax) globalMax = m;
    totalEnergy += m * m;
  }
  if (globalMax < 1e-8) return [];

  // Smooth magnitude slightly for robust speech formant peak detection
  const smoothWin = Math.max(1, Math.round(18 / binRes));
  const threshold = globalMax * 0.14;
  const candidates: Array<{ bin: number; freq: number; mag: number }> = [];

  for (let k = smoothWin + 1; k < maxBin - smoothWin; k++) {
    const m = magnitudes[k];
    if (m > threshold && m >= magnitudes[k - 1] && m >= magnitudes[k + 1]) {
      const alpha = magnitudes[k - 1];
      const beta = magnitudes[k];
      const gamma = magnitudes[k + 1];
      const denom = alpha - 2 * beta + gamma;
      const delta = Math.abs(denom) > 1e-12 ? (0.5 * (alpha - gamma)) / denom : 0;
      const interpBin = k + Math.max(-0.5, Math.min(0.5, delta));
      candidates.push({
        bin: k,
        freq: interpBin * binRes,
        mag: beta,
      });
    }
  }

  // Keep well-separated prominent speech peaks (min 90 Hz apart)
  candidates.sort((a, b) => b.mag - a.mag);
  const selected: Array<{ bin: number; freq: number; mag: number }> = [];
  for (const c of candidates) {
    if (!selected.some((s) => Math.abs(s.freq - c.freq) < 90)) {
      selected.push(c);
    }
    if (selected.length >= 5) break;
  }

  selected.sort((a, b) => a.freq - b.freq);

  return selected.map((p) => {
    const winBins = Math.max(1, Math.round(25 / binRes));
    let peakEnergy = 0;
    for (let k = Math.max(1, p.bin - winBins); k <= Math.min(maxBin, p.bin + winBins); k++) {
      peakEnergy += magnitudes[k] * magnitudes[k];
    }
    const norm = p.mag / globalMax;
    return {
      frequencyHz: p.freq,
      magnitude: p.mag,
      normalizedAmp: norm,
      db: 20 * Math.log10(Math.max(1e-6, norm)),
      energyPct: totalEnergy > 0 ? (peakEnergy / totalEnergy) * 100 : 0,
    };
  });
}

/**
 * Computes the full forward 1D FFT of the fixed audio signal once.
 */
export function analyzeAudioSpectrum(
  samples: Float32Array,
  sampleRate: number
): CachedAudioSpectrum {
  const n = nextPow2(samples.length);
  const re = new Float64Array(n);
  const im = new Float64Array(n);

  for (let i = 0; i < samples.length; i++) {
    re[i] = samples[i];
  }

  fft1d(re, im, false);

  const half = (n >> 1) + 1;
  const magnitudes = new Float32Array(half);
  let maxMag = 0;
  let totalEnergy = 0;
  const scale = 2 / samples.length;

  for (let k = 0; k < half; k++) {
    const mag = Math.hypot(re[k], im[k]) * (k === 0 ? 1 / samples.length : scale);
    magnitudes[k] = mag;
    if (k > 0 && mag > maxMag) maxMag = mag;
    totalEnergy += re[k] * re[k] + im[k] * im[k];
  }

  const peaks = detectSpectrumPeaks(magnitudes, sampleRate, n);

  return {
    n,
    sampleRate,
    originalLength: samples.length,
    re,
    im,
    magnitudes,
    maxMag,
    totalEnergy,
    peaks,
  };
}

/**
 * Applies zero-phase frequency mask H(f) to cached spectrum and performs full IFFT reconstruction.
 */
export function filterAndReconstructAudio(
  cached: CachedAudioSpectrum,
  params: AudioFilterParams
): AudioReconstructionResult {
  const t0 = performance.now();
  const { n, sampleRate, originalLength, re, im, totalEnergy } = cached;
  const half = (n >> 1) + 1;

  const outRe = new Float64Array(n);
  const outIm = new Float64Array(n);
  const magnitudes = new Float32Array(half);
  const maskCurve = new Float32Array(half);

  const binRes = sampleRate / n;
  const scale = 2 / originalLength;
  let retainedEnergy = 0;

  for (let k = 0; k < half; k++) {
    const freq = k * binRes;
    const h = evaluateAudioMaskAtFreq(freq, params);
    maskCurve[k] = h;

    const rr = re[k] * h;
    const ii = im[k] * h;
    outRe[k] = rr;
    outIm[k] = ii;

    if (k > 0 && k < n >> 1) {
      outRe[n - k] = re[n - k] * h;
      outIm[n - k] = im[n - k] * h;
    }

    retainedEnergy += rr * rr + ii * ii;
    magnitudes[k] = Math.hypot(rr, ii) * (k === 0 ? 1 / originalLength : scale);
  }

  fft1d(outRe, outIm, true);

  const samples = new Float32Array(originalLength);
  for (let i = 0; i < originalLength; i++) {
    samples[i] = Math.max(-1, Math.min(1, outRe[i]));
  }

  const peaks = detectSpectrumPeaks(magnitudes, sampleRate, n);
  const processingMs = performance.now() - t0;

  return {
    samples,
    magnitudes,
    maskCurve,
    retainedEnergyPct: totalEnergy > 0 ? Math.min(100, (retainedEnergy / totalEnergy) * 100) : 100,
    peaks,
    processingMs,
  };
}
