import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Play, Square, RotateCcw, Volume2 } from 'lucide-react';
import {
  analyzeAudioSpectrum,
  AudioFilterMode,
  AudioFilterParams,
  AudioReconstructionResult,
  CachedAudioSpectrum,
  filterAndReconstructAudio,
} from '../lib/audioFft';

const AUDIO_URL = '/assets/sample-audio.wav';

const DEFAULT_AUDIO_PARAMS: AudioFilterParams = {
  mode: 'lowpass',
  cutoffHz: 1100,
  centerHz: 1400,
  bandwidthHz: 900,
  transitionHz: 140,
  keepFundamental: true,
  keepFormants: true,
  keepConsonants: false,
};

interface AudioFftLabProps {
  resetSignal: number;
}

function parsePcmWav(buffer: ArrayBuffer): { samples: Float32Array; sampleRate: number } {
  const view = new DataView(buffer);
  const riff =
    String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  const wave =
    String.fromCharCode(view.getUint8(8), view.getUint8(9), view.getUint8(10), view.getUint8(11));
  if (riff !== 'RIFF' || wave !== 'WAVE') {
    throw new Error('Invalid WAV container');
  }

  let offset = 12;
  let sampleRate = 22050;
  let numChannels = 1;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataLength = 0;

  while (offset + 8 <= view.byteLength) {
    const chunkId = String.fromCharCode(
      view.getUint8(offset),
      view.getUint8(offset + 1),
      view.getUint8(offset + 2),
      view.getUint8(offset + 3)
    );
    const chunkSize = view.getUint32(offset + 4, true);
    if (chunkId === 'fmt ') {
      numChannels = view.getUint16(offset + 10, true);
      sampleRate = view.getUint32(offset + 12, true);
      bitsPerSample = view.getUint16(offset + 22, true);
    } else if (chunkId === 'data') {
      dataOffset = offset + 8;
      dataLength = chunkSize;
      break;
    }
    offset += 8 + chunkSize + (chunkSize % 2);
  }

  if (dataOffset < 0 || bitsPerSample !== 16) {
    throw new Error('Unsupported WAV format (expected 16-bit PCM)');
  }

  const bytesPerFrame = numChannels * 2;
  const frameCount = Math.floor(Math.min(dataLength, view.byteLength - dataOffset) / bytesPerFrame);
  const samples = new Float32Array(frameCount);
  for (let i = 0; i < frameCount; i++) {
    samples[i] = view.getInt16(dataOffset + i * bytesPerFrame, true) / 32768;
  }

  return { samples, sampleRate };
}

function findLoudSpeechAnchor(samples: Float32Array, sampleRate: number): number {
  const win = Math.floor(0.1 * sampleRate);
  let bestIdx = Math.floor(0.5 * sampleRate);
  let bestEnergy = -1;
  for (let i = 0; i + win < samples.length; i += Math.floor(0.05 * sampleRate)) {
    let e = 0;
    for (let j = 0; j < win; j += 4) {
      const s = samples[i + j];
      e += s * s;
    }
    if (e > bestEnergy) {
      bestEnergy = e;
      bestIdx = i;
    }
  }
  return bestIdx;
}

export const AudioFftLab: React.FC<AudioFftLabProps> = ({ resetSignal }) => {
  const [params, setParams] = useState<AudioFilterParams>(DEFAULT_AUDIO_PARAMS);
  const [maxPlotHz, setMaxPlotHz] = useState<2500 | 5000>(5000);
  const [waveformWindowMs, setWaveformWindowMs] = useState<40 | 120 | 20000>(40);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [activeSource, setActiveSource] = useState<'original' | 'processed'>('processed');
  const [isPlaying, setIsPlaying] = useState(false);
  const [loopPlayback, setLoopPlayback] = useState(true);
  const [playheadSec, setPlayheadSec] = useState(0);

  const [recon, setRecon] = useState<AudioReconstructionResult | null>(null);
  const [originalPeaks, setOriginalPeaks] = useState<CachedAudioSpectrum['peaks']>([]);
  const [durationSec, setDurationSec] = useState(19.1);
  const [sampleRate, setSampleRate] = useState(22050);
  const [fftSize, setFftSize] = useState(524288);

  const originalSamplesRef = useRef<Float32Array | null>(null);
  const loudAnchorRef = useRef<number>(0);
  const cachedSpectrumRef = useRef<CachedAudioSpectrum | null>(null);
  const spectrumCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const waveformCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const origNodeRef = useRef<AudioBufferSourceNode | null>(null);
  const procNodeRef = useRef<AudioBufferSourceNode | null>(null);
  const origGainRef = useRef<GainNode | null>(null);
  const procGainRef = useRef<GainNode | null>(null);
  const playStartTimeRef = useRef<number>(0);
  const playOffsetRef = useRef<number>(0);
  const rafRef = useRef<number | null>(null);

  const stopAudio = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    try {
      origNodeRef.current?.stop();
      procNodeRef.current?.stop();
    } catch {
      // Ignore already-stopped nodes
    }
    origNodeRef.current = null;
    procNodeRef.current = null;
    setIsPlaying(false);
    setPlayheadSec(0);
    playOffsetRef.current = 0;
  }, []);

  const handleReset = useCallback(() => {
    setParams({
      mode: 'none',
      cutoffHz: 1100,
      centerHz: 1400,
      bandwidthHz: 900,
      transitionHz: 140,
      keepFundamental: true,
      keepFormants: true,
      keepConsonants: true,
    });
  }, []);

  useEffect(() => {
    if (resetSignal > 0) {
      handleReset();
    }
  }, [resetSignal, handleReset]);

  useEffect(() => {
    return () => {
      stopAudio();
      if (audioCtxRef.current && audioCtxRef.current.state !== 'closed') {
        audioCtxRef.current.close().catch(() => {});
      }
    };
  }, [stopAudio]);

  // Load fixed /assets/sample-audio.wav ONCE and compute immutable 1D FFT
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);

    fetch(AUDIO_URL)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.arrayBuffer();
      })
      .then((buf) => {
        if (cancelled) return;
        const { samples, sampleRate: sr } = parsePcmWav(buf);
        originalSamplesRef.current = samples;
        loudAnchorRef.current = findLoudSpeechAnchor(samples, sr);
        setSampleRate(sr);
        setDurationSec(samples.length / sr);

        const cached = analyzeAudioSpectrum(samples, sr);
        cachedSpectrumRef.current = cached;
        setFftSize(cached.n);
        setOriginalPeaks(cached.peaks);
        setLoading(false);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load /assets/sample-audio.wav');
          setLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  // Re-run frequency masking & full IFFT reconstruction whenever filter params change
  useEffect(() => {
    const cached = cachedSpectrumRef.current;
    if (!cached || loading) return;
    const result = filterAndReconstructAudio(cached, params);
    setRecon(result);
  }, [params, loading]);

  const startPlayback = useCallback(
    async (targetSource: 'original' | 'processed', offsetSec = 0) => {
      const orig = originalSamplesRef.current;
      if (!orig || !recon) return;

      if (!audioCtxRef.current || audioCtxRef.current.state === 'closed') {
        audioCtxRef.current = new AudioContext({ sampleRate });
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      try {
        origNodeRef.current?.stop();
        procNodeRef.current?.stop();
      } catch {
        // Ignore
      }
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
      }

      const origBuf = ctx.createBuffer(1, orig.length, sampleRate);
      origBuf.copyToChannel(new Float32Array(orig), 0);

      const procBuf = ctx.createBuffer(1, recon.samples.length, sampleRate);
      procBuf.copyToChannel(new Float32Array(recon.samples), 0);

      const origGain = ctx.createGain();
      const procGain = ctx.createGain();
      origGain.gain.value = targetSource === 'original' ? 1 : 0;
      procGain.gain.value = targetSource === 'processed' ? 1 : 0;

      const origNode = ctx.createBufferSource();
      origNode.buffer = origBuf;
      origNode.loop = loopPlayback;

      const procNode = ctx.createBufferSource();
      procNode.buffer = procBuf;
      procNode.loop = loopPlayback;

      origNode.connect(origGain).connect(ctx.destination);
      procNode.connect(procGain).connect(ctx.destination);

      const startWhen = ctx.currentTime + 0.02;
      const clampedOffset = offsetSec % durationSec;
      origNode.start(startWhen, clampedOffset);
      procNode.start(startWhen, clampedOffset);

      origNode.onended = () => {
        if (!loopPlayback) {
          setIsPlaying(false);
          setPlayheadSec(0);
          playOffsetRef.current = 0;
        }
      };

      origNodeRef.current = origNode;
      procNodeRef.current = procNode;
      origGainRef.current = origGain;
      procGainRef.current = procGain;
      playStartTimeRef.current = startWhen - clampedOffset;
      setActiveSource(targetSource);
      setIsPlaying(true);

      const tick = () => {
        if (!audioCtxRef.current) return;
        const elapsed = audioCtxRef.current.currentTime - playStartTimeRef.current;
        if (!loopPlayback && elapsed >= durationSec) {
          setIsPlaying(false);
          setPlayheadSec(0);
          playOffsetRef.current = 0;
          return;
        }
        const pos = ((elapsed % durationSec) + durationSec) % durationSec;
        playOffsetRef.current = pos;
        setPlayheadSec(pos);
        rafRef.current = requestAnimationFrame(tick);
      };
      rafRef.current = requestAnimationFrame(tick);
    },
    [recon, sampleRate, loopPlayback, durationSec]
  );

  const switchSourceAB = (source: 'original' | 'processed') => {
    setActiveSource(source);
    if (isPlaying && audioCtxRef.current && origGainRef.current && procGainRef.current) {
      const now = audioCtxRef.current.currentTime;
      origGainRef.current.gain.setTargetAtTime(source === 'original' ? 1 : 0, now, 0.015);
      procGainRef.current.gain.setTargetAtTime(source === 'processed' ? 1 : 0, now, 0.015);
    }
  };

  useEffect(() => {
    if (isPlaying) {
      startPlayback(activeSource, playOffsetRef.current);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recon]);

  // Draw Speech Magnitude Spectrum Canvas
  useEffect(() => {
    const canvas = spectrumCanvasRef.current;
    const cached = cachedSpectrumRef.current;
    if (!canvas || !cached || !recon) return;

    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 720;
    const height = canvas.clientHeight || 240;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const pad = { top: 22, right: 16, bottom: 30, left: 46 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 1;
    const freqStep = maxPlotHz === 2500 ? 500 : 1000;
    ctx.font = '11px "IBM Plex Mono", monospace';
    ctx.fillStyle = '#94a3b8';

    for (let f = 0; f <= maxPlotHz; f += freqStep) {
      const x = pad.left + (f / maxPlotHz) * plotW;
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();
      ctx.textAlign = 'center';
      ctx.fillText(`${f}`, x, height - 10);
    }

    for (let lvl = 0; lvl <= 4; lvl++) {
      const y = pad.top + (lvl / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      const ampLabel = (1 - lvl / 4).toFixed(2);
      ctx.textAlign = 'right';
      ctx.fillText(ampLabel, pad.left - 8, y + 4);
    }

    const binRes = cached.sampleRate / cached.n;
    const maxBin = Math.min(cached.magnitudes.length - 1, Math.ceil(maxPlotHz / binRes));
    const maxRefAmp = Math.max(0.001, cached.maxMag);

    // 1. Shaded filter transfer function H(f)
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top + plotH);
    for (let px = 0; px <= plotW; px++) {
      const freq = (px / plotW) * maxPlotHz;
      const bin = Math.min(maxBin, Math.round(freq / binRes));
      const h = recon.maskCurve[bin] ?? 1;
      const y = pad.top + plotH * (1 - h);
      ctx.lineTo(pad.left + px, y);
    }
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.closePath();
    ctx.fillStyle = 'rgba(6, 182, 212, 0.12)';
    ctx.fill();

    ctx.beginPath();
    for (let px = 0; px <= plotW; px++) {
      const freq = (px / plotW) * maxPlotHz;
      const bin = Math.min(maxBin, Math.round(freq / binRes));
      const h = recon.maskCurve[bin] ?? 1;
      const y = pad.top + plotH * (1 - h);
      if (px === 0) ctx.moveTo(pad.left + px, y);
      else ctx.lineTo(pad.left + px, y);
    }
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.65)';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);

    // 2. Original speech spectrum (ghost slate)
    ctx.beginPath();
    for (let px = 0; px <= plotW; px++) {
      const f0 = (px / plotW) * maxPlotHz;
      const f1 = ((px + 1) / plotW) * maxPlotHz;
      const b0 = Math.max(0, Math.floor(f0 / binRes));
      const b1 = Math.min(maxBin, Math.ceil(f1 / binRes));
      let peak = 0;
      for (let b = b0; b <= b1; b++) {
        if (cached.magnitudes[b] > peak) peak = cached.magnitudes[b];
      }
      const norm = Math.min(1, peak / maxRefAmp);
      const y = pad.top + plotH * (1 - norm);
      if (px === 0) ctx.moveTo(pad.left + px, y);
      else ctx.lineTo(pad.left + px, y);
    }
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.5)';
    ctx.lineWidth = 1.25;
    ctx.stroke();

    // 3. Processed speech spectrum
    ctx.beginPath();
    for (let px = 0; px <= plotW; px++) {
      const f0 = (px / plotW) * maxPlotHz;
      const f1 = ((px + 1) / plotW) * maxPlotHz;
      const b0 = Math.max(0, Math.floor(f0 / binRes));
      const b1 = Math.min(maxBin, Math.ceil(f1 / binRes));
      let peak = 0;
      for (let b = b0; b <= b1; b++) {
        if (recon.magnitudes[b] > peak) peak = recon.magnitudes[b];
      }
      const norm = Math.min(1, peak / maxRefAmp);
      const y = pad.top + plotH * (1 - norm);
      if (px === 0) ctx.moveTo(pad.left + px, y);
      else ctx.lineTo(pad.left + px, y);
    }
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // 4. Detected formant/pitch peak markers
    for (const p of cached.peaks) {
      if (p.frequencyHz > maxPlotHz) continue;
      const x = pad.left + (p.frequencyHz / maxPlotHz) * plotW;
      const bin = Math.round(p.frequencyHz / binRes);
      const activeNorm = Math.min(1, (recon.magnitudes[bin] ?? 0) / maxRefAmp);
      const y = pad.top + plotH * (1 - activeNorm);

      ctx.fillStyle = activeNorm > 0.08 ? '#f59e0b' : 'rgba(148,163,184,0.45)';
      ctx.beginPath();
      ctx.arc(x, y, 3.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.font = '600 10px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${p.frequencyHz.toFixed(0)} Hz`, x, Math.max(pad.top + 10, y - 8));
    }

    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.textAlign = 'right';
    ctx.fillText('Frequency (Hz)', width - pad.right, height - 10);
  }, [recon, maxPlotHz]);

  // Draw Time-Domain Waveform Comparison Canvas
  useEffect(() => {
    const canvas = waveformCanvasRef.current;
    const orig = originalSamplesRef.current;
    if (!canvas || !orig || !recon) return;

    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 720;
    const height = canvas.clientHeight || 200;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const pad = { top: 14, right: 16, bottom: 26, left: 46 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    const midY = pad.top + plotH / 2;

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, midY);
    ctx.lineTo(pad.left + plotW, midY);
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left + plotW, pad.top);
    ctx.moveTo(pad.left, pad.top + plotH);
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.stroke();

    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillStyle = '#64748b';
    ctx.textAlign = 'right';
    ctx.fillText('+1.0', pad.left - 8, pad.top + 8);
    ctx.fillText('0.0', pad.left - 8, midY + 3);
    ctx.fillText('-1.0', pad.left - 8, pad.top + plotH);

    const totalSamples = orig.length;
    const isFull = waveformWindowMs >= 20000;
    const windowSamples = isFull
      ? totalSamples
      : Math.min(totalSamples, Math.round((waveformWindowMs / 1000) * sampleRate));
    const startSample = isFull ? 0 : Math.min(totalSamples - windowSamples, loudAnchorRef.current);
    const endSample = Math.min(totalSamples, startSample + windowSamples);
    const span = Math.max(1, endSample - startSample);

    const drawSeries = (arr: Float32Array, stroke: string, lineWidth: number) => {
      ctx.beginPath();
      if (isFull) {
        // Draw min/max envelope per pixel for full spoken clip clarity
        for (let px = 0; px < plotW; px++) {
          const s0 = startSample + Math.floor((px / plotW) * span);
          const s1 = Math.min(endSample, startSample + Math.floor(((px + 1) / plotW) * span) + 1);
          let minV = 1;
          let maxV = -1;
          for (let s = s0; s < s1; s += 8) {
            const v = arr[s];
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
          }
          const x = pad.left + px;
          ctx.moveTo(x, midY - maxV * (plotH * 0.45));
          ctx.lineTo(x, midY - minV * (plotH * 0.45));
        }
      } else {
        for (let px = 0; px <= plotW; px++) {
          const idx = startSample + Math.floor((px / plotW) * (span - 1));
          const y = midY - arr[idx] * (plotH * 0.45);
          if (px === 0) ctx.moveTo(pad.left + px, y);
          else ctx.lineTo(pad.left + px, y);
        }
      }
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    };

    drawSeries(orig, 'rgba(148, 163, 184, 0.65)', 1.1);
    drawSeries(recon.samples, '#2563eb', isFull ? 1.0 : 1.75);

    ctx.fillStyle = '#64748b';
    ctx.textAlign = 'center';
    for (let i = 0; i <= 4; i++) {
      const x = pad.left + (i / 4) * plotW;
      const ms = (startSample / sampleRate) * 1000 + (i / 4) * (span / sampleRate) * 1000;
      ctx.fillText(isFull ? `${(ms / 1000).toFixed(1)}s` : `${ms.toFixed(0)}ms`, x, height - 8);
    }

    if (isPlaying && isFull) {
      const px = pad.left + (playheadSec / durationSec) * plotW;
      ctx.strokeStyle = '#d97706';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + plotH);
      ctx.stroke();
    }
  }, [recon, waveformWindowMs, sampleRate, isPlaying, playheadSec, durationSec]);

  const filterModes: Array<{ id: AudioFilterMode; label: string }> = [
    { id: 'none', label: 'All-Pass' },
    { id: 'speech-bands', label: 'Speech Bands' },
    { id: 'lowpass', label: 'Low-Pass' },
    { id: 'highpass', label: 'High-Pass' },
    { id: 'bandpass', label: 'Band-Pass' },
    { id: 'bandstop', label: 'Notch' },
  ];

  const activePeakSummary = useMemo(() => {
    if (!recon || recon.peaks.length === 0) return 'All dominant speech bands attenuated.';
    return recon.peaks.map((p) => `${p.frequencyHz.toFixed(0)} Hz`).join(' · ');
  }, [recon]);

  const binRes = sampleRate / fftSize;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-6 items-start">
      {/* Left Control Column */}
      <aside className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">1D Speech FFT Controls</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Spoken FFT explanation · {(sampleRate / 1000).toFixed(2)} kHz
            </p>
          </div>
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>
        </div>

        {/* Filter Mode */}
        <div className="space-y-2">
          <label className="block text-xs font-medium text-slate-700">Spectral Filter Mode</label>
          <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md">
            {filterModes.map((fm) => (
              <button
                key={fm.id}
                type="button"
                onClick={() => setParams((p) => ({ ...p, mode: fm.id }))}
                className={`px-2 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  params.mode === fm.id
                    ? 'bg-white text-blue-700 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {fm.label}
              </button>
            ))}
          </div>
        </div>

        {/* Speech Band Isolation Switches */}
        {params.mode === 'speech-bands' && (
          <div className="space-y-2.5 bg-slate-50 border border-slate-200 rounded-md p-3">
            <div className="text-xs font-medium text-slate-800">Toggle Spoken Frequency Bands</div>
            <label className="flex items-center justify-between text-xs text-slate-700 cursor-pointer">
              <span>Vocal Pitch (60–350 Hz)</span>
              <input
                type="checkbox"
                checked={params.keepFundamental}
                onChange={(e) => setParams((p) => ({ ...p, keepFundamental: e.target.checked }))}
                className="rounded border-slate-300 text-blue-600"
              />
            </label>
            <label className="flex items-center justify-between text-xs text-slate-700 cursor-pointer">
              <span>Vowel Formants (350–2k Hz)</span>
              <input
                type="checkbox"
                checked={params.keepFormants}
                onChange={(e) => setParams((p) => ({ ...p, keepFormants: e.target.checked }))}
                className="rounded border-slate-300 text-blue-600"
              />
            </label>
            <label className="flex items-center justify-between text-xs text-slate-700 cursor-pointer">
              <span>Consonants (2k–8k Hz)</span>
              <input
                type="checkbox"
                checked={params.keepConsonants}
                onChange={(e) => setParams((p) => ({ ...p, keepConsonants: e.target.checked }))}
                className="rounded border-slate-300 text-blue-600"
              />
            </label>
          </div>
        )}

        {/* Cutoff / Center Frequency */}
        {(params.mode === 'lowpass' || params.mode === 'highpass') && (
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <label htmlFor="audio-cutoff" className="text-xs font-medium text-slate-700">
                Cutoff Frequency f_c
              </label>
              <span className="text-xs font-mono tabular-nums font-semibold text-blue-700">
                {params.cutoffHz} Hz
              </span>
            </div>
            <input
              id="audio-cutoff"
              type="range"
              min={150}
              max={4800}
              step={50}
              value={params.cutoffHz}
              onChange={(e) => setParams((p) => ({ ...p, cutoffHz: Number(e.target.value) }))}
              className="w-full lab-slider"
            />
            <div className="flex items-center justify-between gap-1.5 pt-1">
              {[
                { label: 'Muffled (600)', val: 600 },
                { label: 'Mid (1400)', val: 1400 },
                { label: 'Crisp (3200)', val: 3200 },
              ].map((preset) => (
                <button
                  key={preset.val}
                  type="button"
                  onClick={() => setParams((p) => ({ ...p, cutoffHz: preset.val }))}
                  className="flex-1 py-1 px-1.5 text-[11px] font-mono tabular-nums text-slate-600 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded transition-colors cursor-pointer whitespace-nowrap"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>
        )}

        {(params.mode === 'bandpass' || params.mode === 'bandstop') && (
          <div className="space-y-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <label htmlFor="audio-center" className="text-xs font-medium text-slate-700">
                  Center Frequency f₀
                </label>
                <span className="text-xs font-mono tabular-nums font-semibold text-blue-700">
                  {params.centerHz} Hz
                </span>
              </div>
              <input
                id="audio-center"
                type="range"
                min={200}
                max={4000}
                step={50}
                value={params.centerHz}
                onChange={(e) => setParams((p) => ({ ...p, centerHz: Number(e.target.value) }))}
                className="w-full lab-slider"
              />
            </div>
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <label htmlFor="audio-bw" className="text-xs font-medium text-slate-700">
                  Bandwidth Δf
                </label>
                <span className="text-xs font-mono tabular-nums font-semibold text-blue-700">
                  {params.bandwidthHz} Hz
                </span>
              </div>
              <input
                id="audio-bw"
                type="range"
                min={100}
                max={2600}
                step={50}
                value={params.bandwidthHz}
                onChange={(e) => setParams((p) => ({ ...p, bandwidthHz: Number(e.target.value) }))}
                className="w-full lab-slider"
              />
            </div>
          </div>
        )}

        {params.mode !== 'none' && params.mode !== 'speech-bands' && (
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <label htmlFor="audio-rolloff" className="text-xs font-medium text-slate-700">
                Transition Skirt Width
              </label>
              <span className="text-xs font-mono tabular-nums text-slate-700">
                {params.transitionHz} Hz
              </span>
            </div>
            <input
              id="audio-rolloff"
              type="range"
              min={40}
              max={600}
              step={20}
              value={params.transitionHz}
              onChange={(e) => setParams((p) => ({ ...p, transitionHz: Number(e.target.value) }))}
              className="w-full lab-slider"
            />
          </div>
        )}

        {/* Playback Comparison Deck */}
        <div className="space-y-3 pt-3 border-t border-slate-100">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-900 inline-flex items-center gap-1.5">
              <Volume2 className="w-3.5 h-3.5 text-blue-600" />
              A/B Speech Comparison
            </span>
            <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-600 cursor-pointer">
              <input
                type="checkbox"
                checked={loopPlayback}
                onChange={(e) => setLoopPlayback(e.target.checked)}
                className="rounded border-slate-300 text-blue-600"
              />
              Loop
            </label>
          </div>

          <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md">
            <button
              type="button"
              onClick={() => switchSourceAB('original')}
              className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                activeSource === 'original'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              A: Original Voice
            </button>
            <button
              type="button"
              onClick={() => switchSourceAB('processed')}
              className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                activeSource === 'processed'
                  ? 'bg-white text-blue-700 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              B: Filtered IFFT
            </button>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={loading || !recon}
              onClick={() => startPlayback(activeSource, playOffsetRef.current)}
              className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-md transition-colors cursor-pointer disabled:opacity-50 whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5" />
              {isPlaying ? 'Restart' : `Play ${activeSource === 'original' ? 'Original' : 'Processed'}`}
            </button>
            <button
              type="button"
              disabled={!isPlaying}
              onClick={stopAudio}
              className="inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors cursor-pointer disabled:opacity-40 whitespace-nowrap"
            >
              <Square className="w-3.5 h-3.5" />
              Stop
            </button>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-md p-2.5 text-[11px] text-slate-600 leading-relaxed">
            <span className="font-semibold text-slate-800">Spoken Recording: </span>
            &ldquo;The Fast Fourier Transform converts a time-domain signal into its frequency components. Instead of N squared operations like a direct DFT, butterfly stages split the signal recursively to N log N...&rdquo;
          </div>
        </div>
      </aside>

      {/* Main Analytical Stage */}
      <div className="space-y-4 min-w-0">
        {/* Quantitative Readout Strip */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
            <div className="text-[11px] font-medium text-slate-500">1D FFT Size</div>
            <div className="text-lg font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
              {fftSize.toLocaleString()} <span className="text-xs font-normal text-slate-400">pts</span>
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
            <div className="text-[11px] font-medium text-slate-500">Bin Resolution</div>
            <div className="text-lg font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
              {binRes.toFixed(3)} <span className="text-xs font-normal text-slate-400">Hz</span>
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
            <div className="text-[11px] font-medium text-slate-500">Spectral Energy Kept</div>
            <div className="text-lg font-mono tabular-nums font-semibold text-blue-700 mt-0.5">
              {(recon?.retainedEnergyPct ?? 100).toFixed(1)} <span className="text-xs font-normal text-slate-400">%</span>
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
            <div className="text-[11px] font-medium text-slate-500">IFFT Latency</div>
            <div className="text-lg font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
              {(recon?.processingMs ?? 0).toFixed(1)} <span className="text-xs font-normal text-slate-400">ms</span>
            </div>
          </div>
        </div>

        {error && (
          <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 text-sm text-rose-800">
            {error}
          </div>
        )}

        {/* 1D Magnitude Spectrum + Mask */}
        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-xs font-semibold text-slate-900">
                1D Speech FFT Magnitude Spectrum &amp; Formant Peaks
              </h3>
              <p className="text-[11px] text-slate-500">
                Active dominant peaks: <span className="font-mono text-slate-700">{activePeakSummary}</span>
              </p>
            </div>
            <div className="flex items-center gap-3 text-[11px]">
              <span className="inline-flex items-center gap-1.5 text-slate-600">
                <span className="w-3 h-0.5 bg-slate-400 inline-block" /> Original
              </span>
              <span className="inline-flex items-center gap-1.5 text-slate-600">
                <span className="w-3 h-0.5 bg-sky-400 inline-block" /> Filtered
              </span>
              <span className="inline-flex items-center gap-1.5 text-slate-600">
                <span className="w-3 h-0.5 border-t border-dashed border-cyan-400 inline-block" /> Mask H(f)
              </span>
              <div className="inline-flex p-0.5 bg-slate-100 rounded">
                <button
                  type="button"
                  onClick={() => setMaxPlotHz(2500)}
                  className={`px-2 py-0.5 rounded font-mono cursor-pointer ${
                    maxPlotHz === 2500 ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  0–2.5 kHz
                </button>
                <button
                  type="button"
                  onClick={() => setMaxPlotHz(5000)}
                  className={`px-2 py-0.5 rounded font-mono cursor-pointer ${
                    maxPlotHz === 5000 ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  0–5.0 kHz
                </button>
              </div>
            </div>
          </div>
          <div className="w-full h-56 rounded border border-slate-200 overflow-hidden bg-slate-900">
            <canvas ref={spectrumCanvasRef} className="w-full h-full block" />
          </div>
        </div>

        {/* Time-Domain Waveform Comparison */}
        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-xs font-semibold text-slate-900">
                Speech Waveform (Original vs. IFFT Reconstructed)
              </h3>
              <p className="text-[11px] text-slate-500">
                Compare voiced pitch oscillations and envelope clarity before and after inverse FFT.
              </p>
            </div>
            <div className="inline-flex p-0.5 bg-slate-100 rounded text-[11px]">
              {[
                { ms: 40 as const, label: '40 ms' },
                { ms: 120 as const, label: '120 ms' },
                { ms: 20000 as const, label: `Full ${durationSec.toFixed(1)} s` },
              ].map((w) => (
                <button
                  key={w.ms}
                  type="button"
                  onClick={() => setWaveformWindowMs(w.ms)}
                  className={`px-2.5 py-0.5 rounded font-mono cursor-pointer whitespace-nowrap ${
                    waveformWindowMs === w.ms ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  {w.label}
                </button>
              ))}
            </div>
          </div>
          <div className="w-full h-44 rounded border border-slate-200 overflow-hidden bg-white">
            <canvas ref={waveformCanvasRef} className="w-full h-full block" />
          </div>
        </div>

        {/* Detected Peaks Table */}
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-4 py-2.5 border-b border-slate-100 flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-900">Dominant Vocal Pitch &amp; Formant Peaks</span>
            <span className="text-[11px] font-mono text-slate-500">Parabolic Bin Interpolation</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="bg-slate-50 text-slate-500 border-b border-slate-200">
                  <th className="py-2 px-4 font-medium">Peak</th>
                  <th className="py-2 px-4 font-medium">Original Freq</th>
                  <th className="py-2 px-4 font-medium">Relative Level</th>
                  <th className="py-2 px-4 font-medium">Band Energy</th>
                  <th className="py-2 px-4 font-medium">Filtered Gain</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {originalPeaks.map((pk, idx) => {
                  const bin = Math.round(pk.frequencyHz / binRes);
                  const gain = recon?.maskCurve[bin] ?? 1;
                  return (
                    <tr key={pk.frequencyHz} className="hover:bg-slate-50/70">
                      <td className="py-2 px-4 font-sans font-medium text-slate-800">
                        Peak {idx + 1}
                      </td>
                      <td className="py-2 px-4 text-slate-900">{pk.frequencyHz.toFixed(1)} Hz</td>
                      <td className="py-2 px-4 text-slate-700">{pk.db.toFixed(1)} dB</td>
                      <td className="py-2 px-4 text-slate-700">{pk.energyPct.toFixed(1)} %</td>
                      <td className="py-2 px-4">
                        <span className={gain > 0.5 ? 'text-blue-700 font-semibold' : 'text-amber-700'}>
                          {(gain * 100).toFixed(0)} % ({gain > 0.5 ? 'Passed' : 'Attenuated'})
                        </span>
                      </td>
                    </tr>
                  );
                })}
                {originalPeaks.length === 0 && !loading && (
                  <tr>
                    <td colSpan={5} className="py-4 px-4 text-center text-slate-500 font-sans">
                      No dominant spectral peaks detected.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
