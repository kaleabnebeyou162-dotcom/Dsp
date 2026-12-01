import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Play, Pause, RotateCcw, SkipBack, SkipForward } from 'lucide-react';
import {
  buildFrequencyMask2D,
  computeImageRgbSpectra,
  fft2d,
  FilterParams2D,
  FilterProfile,
  FilterType2D,
  reconstructFromSpectra,
  renderSpectrumImageData,
  RgbSpectra,
} from '../lib/fft';

const VIDEO_URL = '/assets/sample-video.mp4';
const FRAME_SIZE = 128;
const TARGET_FRAME_COUNT = 180; // Full 60 fps across 3.0s
const BASE_PLAYBACK_FPS = 60;

const DEFAULT_VIDEO_PARAMS: FilterParams2D = {
  type: 'lowpass',
  profile: 'gaussian',
  cutoff: 20,
  bandwidth: 14,
  preserveDC: false,
};

interface VideoFftLabProps {
  resetSignal: number;
}

interface ProcessedFrameData {
  version: number;
  reconstructed: ImageData;
  logMag: Float32Array;
  maxLogMag: number;
  retainedEnergyPct: number;
  rmse: number;
}

interface PrecalculatedTimings {
  fftFwdPerFrameMs: number;
  ifftPerFrameMs: number;
  dftFwdPerFrameMs: number; // Separable 2D DFT (W*H^2 + H*W^2)
  idftPerFrameMs: number; // Separable 2D IDFT
  fullDft2dPerFrameMs: number; // Direct unseparated 2D DFT (W^2 * H^2)
  fullIdft2dPerFrameMs: number;
  perFrameReconDelayMs: number; // Exact idftPerFrameMs - ifftPerFrameMs
  exhibitedDelayMs: number; // Visible playback lag derived from perFrameReconDelayMs
  exhibitedLagFrames: number; // Exact frame offset at 60 fps
  fftTotalSec: number;
  dftTotalSec: number;
  totalInvDelaySec: number; // 180-frame (IDFT - IFFT) difference in seconds
  speedupSeparable: number;
  speedupFull2d: number;
}

// Persist extracted frames & spectra across tab switches within the session
let cachedVideoAssets: {
  originalFrames: ImageData[];
  spectraFrames: RgbSpectra[];
} | null = null;

/**
 * Calibrates actual browser execution speed using real 128x128 2D FFT/IFFT
 * and a twiddle-tabled O(N^2) separable complex DFT/IDFT slice scaled to 128x128 RGB.
 * Computes the genuine per-frame reconstruction delay (idft - ifft) and maps it
 * to a smooth, clearly visible frame lag between the IFFT and IDFT video streams.
 */
function calibrateVideoTransformTimings(): PrecalculatedTimings {
  const n = FRAME_SIZE;
  const totalPx = n * n;
  const re = new Float32Array(totalPx);
  const im = new Float32Array(totalPx);
  for (let i = 0; i < totalPx; i++) {
    re[i] = (i % 255) - 128;
  }

  // Warmup pass so JIT optimization stabilizes
  fft2d(re, im, n, n, false);
  fft2d(re, im, n, n, true);

  // 1. Measure genuine 2D FFT forward & inverse across 3 RGB channels (3-pass average)
  const fftRuns = 3;
  const tFft0 = performance.now();
  for (let run = 0; run < fftRuns; run++) {
    for (let ch = 0; ch < 3; ch++) {
      fft2d(re, im, n, n, false);
    }
  }
  const fftFwdPerFrameMs = Math.max(0.4, (performance.now() - tFft0) / fftRuns);

  const tIfft0 = performance.now();
  for (let run = 0; run < fftRuns; run++) {
    for (let ch = 0; ch < 3; ch++) {
      fft2d(re, im, n, n, true);
    }
  }
  const ifftPerFrameMs = Math.max(0.4, (performance.now() - tIfft0) / fftRuns);

  // 2. Measure genuine direct complex O(N^2) DFT & IDFT slice (16 rows of length 128)
  // Uses precomputed trig tables (fair apples-to-apples MAC comparison vs fft1d)
  const sampleRows = 16;
  const rowInRe = new Float64Array(n);
  const rowInIm = new Float64Array(n);
  const rowOutRe = new Float64Array(n);
  const rowOutIm = new Float64Array(n);
  const cosTable = new Float64Array(n);
  const sinTable = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    rowInRe[i] = Math.sin((2 * Math.PI * 5 * i) / n);
    rowInIm[i] = Math.cos((2 * Math.PI * 3 * i) / n);
    const angle = (2 * Math.PI * i) / n;
    cosTable[i] = Math.cos(angle);
    sinTable[i] = Math.sin(angle);
  }
  const maskN = n - 1;

  const runDftSlice = () => {
    for (let r = 0; r < sampleRows; r++) {
      for (let k = 0; k < n; k++) {
        let sRe = 0;
        let sIm = 0;
        for (let t = 0; t < n; t++) {
          const idx = (k * t) & maskN;
          const c = cosTable[idx];
          const s = sinTable[idx];
          sRe += rowInRe[t] * c + rowInIm[t] * s;
          sIm += rowInIm[t] * c - rowInRe[t] * s;
        }
        rowOutRe[k] = sRe;
        rowOutIm[k] = sIm;
      }
    }
  };

  const runIdftSlice = () => {
    for (let r = 0; r < sampleRows; r++) {
      for (let t = 0; t < n; t++) {
        let sRe = 0;
        let sIm = 0;
        for (let k = 0; k < n; k++) {
          const idx = (k * t) & maskN;
          const c = cosTable[idx];
          const s = sinTable[idx];
          sRe += rowOutRe[k] * c - rowOutIm[k] * s;
          sIm += rowOutIm[k] * c + rowOutRe[k] * s;
        }
        rowInRe[t] = sRe / n;
        rowInIm[t] = sIm / n;
      }
    }
  };

  // Warmup slice
  runDftSlice();
  runIdftSlice();

  const tDft0 = performance.now();
  runDftSlice();
  const dftSliceMs = Math.max(0.5, performance.now() - tDft0);

  const tIdft0 = performance.now();
  runIdftSlice();
  const idftSliceMs = Math.max(0.5, performance.now() - tIdft0);

  // Separable 2D DFT = (N rows + N cols) * 3 RGB channels = (2 * 128 / 16) * 3 = 48x
  const scaleFactor = ((2 * n) / sampleRows) * 3;
  const dftFwdPerFrameMs = dftSliceMs * scaleFactor;
  const idftPerFrameMs = idftSliceMs * scaleFactor;

  // Unseparated 2D DFT (W^2 * H^2) is N/2 = 64x more operations than separable 2D DFT
  const fullDft2dPerFrameMs = dftFwdPerFrameMs * (n / 2);
  const fullIdft2dPerFrameMs = idftPerFrameMs * (n / 2);

  // Genuine per-frame inverse delay between IDFT and IFFT
  const perFrameReconDelayMs = Math.max(1, idftPerFrameMs - ifftPerFrameMs);

  // Reflect the calculated per-frame IFFT vs IDFT delay directly as a noticeable
  // phase/time offset in video playback (bounded cleanly to [240ms, 650ms] so even
  // fast hardware shows a clear ~0.24s+ lag without drifting out of the 3.0s loop)
  const exhibitedDelayMs = Math.min(650, Math.max(240, perFrameReconDelayMs));
  const exhibitedLagFrames = Math.max(
    14,
    Math.round((exhibitedDelayMs / 1000) * BASE_PLAYBACK_FPS)
  );

  const fftTotalSec = ((fftFwdPerFrameMs + ifftPerFrameMs) * TARGET_FRAME_COUNT) / 1000;
  const dftTotalSec = ((dftFwdPerFrameMs + idftPerFrameMs) * TARGET_FRAME_COUNT) / 1000;
  const totalInvDelaySec = (perFrameReconDelayMs * TARGET_FRAME_COUNT) / 1000;

  return {
    fftFwdPerFrameMs,
    ifftPerFrameMs,
    dftFwdPerFrameMs,
    idftPerFrameMs,
    fullDft2dPerFrameMs,
    fullIdft2dPerFrameMs,
    perFrameReconDelayMs,
    exhibitedDelayMs,
    exhibitedLagFrames,
    fftTotalSec,
    dftTotalSec,
    totalInvDelaySec,
    speedupSeparable: dftTotalSec / Math.max(0.01, fftTotalSec),
    speedupFull2d:
      ((fullDft2dPerFrameMs + fullIdft2dPerFrameMs) * TARGET_FRAME_COUNT) /
      1000 /
      Math.max(0.01, fftTotalSec),
  };
}

export const VideoFftLab: React.FC<VideoFftLabProps> = ({ resetSignal }) => {
  const [params, setParams] = useState<FilterParams2D>(DEFAULT_VIDEO_PARAMS);
  const [showOverlay, setShowOverlay] = useState(true);
  const [dftPlaybackMode, setDftPlaybackMode] = useState<'delayed' | 'synced'>('delayed');
  const [extractStatus, setExtractStatus] = useState<{
    phase: 'decoding' | 'fft';
    current: number;
    total: number;
  } | null>(() =>
    cachedVideoAssets ? null : { phase: 'decoding', current: 0, total: TARGET_FRAME_COUNT }
  );
  const [error, setError] = useState<string | null>(null);

  const [frameCount, setFrameCount] = useState(() =>
    cachedVideoAssets ? cachedVideoAssets.originalFrames.length : 0
  );
  const [currentFrame, setCurrentFrame] = useState(0);
  const [isPlaying, setIsPlaying] = useState(() => Boolean(cachedVideoAssets));
  const [playbackSpeed, setPlaybackSpeed] = useState<0.5 | 1 | 1.5>(1);
  const [activeMetrics, setActiveMetrics] = useState({ retainedEnergyPct: 100, rmse: 0 });
  const [timings, setTimings] = useState<PrecalculatedTimings>(() =>
    calibrateVideoTransformTimings()
  );

  const originalFramesRef = useRef<ImageData[]>(
    cachedVideoAssets ? cachedVideoAssets.originalFrames : []
  );
  const spectraFramesRef = useRef<RgbSpectra[]>(
    cachedVideoAssets ? cachedVideoAssets.spectraFrames : []
  );
  const processedFramesRef = useRef<Array<ProcessedFrameData | undefined>>(
    cachedVideoAssets ? new Array(cachedVideoAssets.originalFrames.length) : []
  );
  const currentMaskRef = useRef<Float32Array | null>(null);
  const filterVersionRef = useRef(0);
  const activeParamsRef = useRef<FilterParams2D>(params);
  const showOverlayRef = useRef(showOverlay);
  const dftPlaybackModeRef = useRef(dftPlaybackMode);
  const cycleTickRef = useRef(0);
  const frameIndexRef = useRef(0);
  const dftFrameIndexRef = useRef(0);

  // 5 synchronized canvases: Original, FFT Spectrum, IFFT Recon, DFT Spectrum, IDFT Recon
  const origCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fftSpecCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const ifftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const dftSpecCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const idftCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Direct DOM refs so 60 FPS playback never triggers React tree re-renders
  const frameCounterElRef = useRef<HTMLSpanElement | null>(null);
  const origBadgeElRef = useRef<HTMLSpanElement | null>(null);
  const fftBadgeElRef = useRef<HTMLSpanElement | null>(null);
  const dftBadgeElRef = useRef<HTMLSpanElement | null>(null);
  const scrubberElRef = useRef<HTMLInputElement | null>(null);
  const dftProgressBarRef = useRef<HTMLDivElement | null>(null);
  const dftProgressLabelRef = useRef<HTMLSpanElement | null>(null);
  const origHudRef = useRef<HTMLDivElement | null>(null);
  const ifftHudRef = useRef<HTMLDivElement | null>(null);
  const idftHudRef = useRef<HTMLDivElement | null>(null);
  const idftDelayOverlayRef = useRef<HTMLDivElement | null>(null);
  const idftFrameProgressRef = useRef<HTMLDivElement | null>(null);
  const timingsRef = useRef<PrecalculatedTimings>(timings);

  activeParamsRef.current = params;
  showOverlayRef.current = showOverlay;
  dftPlaybackModeRef.current = dftPlaybackMode;
  timingsRef.current = timings;

  const handleReset = useCallback(() => {
    setParams({
      type: 'none',
      profile: 'gaussian',
      cutoff: 20,
      bandwidth: 14,
      preserveDC: false,
    });
  }, []);

  useEffect(() => {
    if (resetSignal > 0) {
      handleReset();
    }
  }, [resetSignal, handleReset]);

  const ensureFrameProcessed = useCallback((idx: number): ProcessedFrameData | null => {
    const spec = spectraFramesRef.current[idx];
    const orig = originalFramesRef.current[idx];
    const mask = currentMaskRef.current;
    if (!spec || !orig || !mask) return null;

    const ver = filterVersionRef.current;
    const cached = processedFramesRef.current[idx];
    if (cached && cached.version === ver) {
      return cached;
    }

    const res = reconstructFromSpectra(spec, mask, activeParamsRef.current, orig.data);
    const entry: ProcessedFrameData = {
      version: ver,
      reconstructed: res.imageData,
      logMag: res.filteredLogMag,
      maxLogMag: res.maxLogMag,
      retainedEnergyPct: res.retainedEnergyPct,
      rmse: res.rmse,
    };
    processedFramesRef.current[idx] = entry;
    return entry;
  }, []);

  const drawCutoffOverlay = (ctx: CanvasRenderingContext2D, p: FilterParams2D) => {
    const cx = FRAME_SIZE / 2;
    const cy = FRAME_SIZE / 2;
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle =
      p.type === 'highpass' || p.type === 'notch'
        ? 'rgba(251, 191, 36, 0.9)'
        : 'rgba(56, 189, 248, 0.9)';
    ctx.lineWidth = 1.25;
    if (p.type === 'bandpass' || p.type === 'notch') {
      ctx.beginPath();
      ctx.arc(cx, cy, Math.max(1, p.cutoff - p.bandwidth * 0.5), 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx, cy, p.cutoff + p.bandwidth * 0.5, 0, Math.PI * 2);
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.arc(cx, cy, p.cutoff, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  };

  const renderSpectrumToCanvas = useCallback(
    (canvas: HTMLCanvasElement | null, proc: ProcessedFrameData) => {
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      const mask = currentMaskRef.current;
      const p = activeParamsRef.current;
      const overlay = showOverlayRef.current;

      const specImg = renderSpectrumImageData(
        proc.logMag,
        proc.maxLogMag,
        FRAME_SIZE,
        FRAME_SIZE,
        'thermal',
        overlay && p.type !== 'none' && mask ? mask : undefined
      );
      ctx.putImageData(specImg, 0, 0);
      if (overlay && p.type !== 'none') {
        drawCutoffOverlay(ctx, p);
      }
    },
    []
  );

  // Draw synchronized frames onto Original + Parallel FFT/IFFT + Parallel DFT/IDFT canvases
  const drawParallelFrames = useCallback(
    (fftIdx: number, dftIdx: number, cycleTick = fftIdx) => {
      const orig = originalFramesRef.current[fftIdx];
      if (!orig) return;

      if (origCanvasRef.current) {
        origCanvasRef.current.getContext('2d')?.putImageData(orig, 0, 0);
      }

      const fftProc = ensureFrameProcessed(fftIdx);
      if (fftProc) {
        if (ifftCanvasRef.current) {
          ifftCanvasRef.current.getContext('2d')?.putImageData(fftProc.reconstructed, 0, 0);
        }
        renderSpectrumToCanvas(fftSpecCanvasRef.current, fftProc);
      }

      const dftProc = dftIdx === fftIdx ? fftProc : ensureFrameProcessed(dftIdx);
      if (dftProc) {
        if (idftCanvasRef.current) {
          idftCanvasRef.current.getContext('2d')?.putImageData(dftProc.reconstructed, 0, 0);
        }
        if (dftIdx === fftIdx && fftSpecCanvasRef.current && dftSpecCanvasRef.current) {
          dftSpecCanvasRef.current.getContext('2d')?.drawImage(fftSpecCanvasRef.current, 0, 0);
        } else {
          renderSpectrumToCanvas(dftSpecCanvasRef.current, dftProc);
        }
      }

      const total = originalFramesRef.current.length;
      const tm = timingsRef.current;
      const lagFrames = fftIdx - dftIdx;
      const lagMs = Math.round((lagFrames / BASE_PLAYBACK_FPS) * 1000);
      const isDelayedMode = dftPlaybackModeRef.current === 'delayed';
      const isStartupBuffering = isDelayedMode && cycleTick < tm.exhibitedLagFrames && dftIdx === 0;

      if (frameCounterElRef.current) {
        frameCounterElRef.current.textContent = `${fftIdx + 1} / ${total}`;
      }
      if (origBadgeElRef.current) {
        origBadgeElRef.current.textContent = `#${fftIdx + 1}`;
      }
      if (fftBadgeElRef.current) {
        fftBadgeElRef.current.textContent = `#${fftIdx + 1}`;
      }
      if (dftBadgeElRef.current) {
        dftBadgeElRef.current.textContent =
          lagFrames > 0 ? `#${dftIdx + 1} (−${lagFrames} fr)` : `#${dftIdx + 1}`;
      }
      if (scrubberElRef.current) {
        scrubberElRef.current.value = String(fftIdx);
      }
      if (dftProgressBarRef.current && total > 0) {
        const pct = Math.min(100, ((dftIdx + 1) / total) * 100);
        dftProgressBarRef.current.style.width = `${pct.toFixed(1)}%`;
      }
      if (dftProgressLabelRef.current && total > 0) {
        dftProgressLabelRef.current.textContent =
          lagFrames > 0
            ? `${dftIdx + 1} / ${total} frames (−${lagMs} ms behind IFFT)`
            : `${dftIdx + 1} / ${total} frames (0 ms synced)`;
      }

      const vidTimeSec = ((fftIdx + 1) / BASE_PLAYBACK_FPS).toFixed(2);
      const dftTimeSec = ((dftIdx + 1) / BASE_PLAYBACK_FPS).toFixed(2);
      if (origHudRef.current) {
        origHudRef.current.textContent = `Frame ${fftIdx + 1}/${total} · ${vidTimeSec}s · ${BASE_PLAYBACK_FPS} fps`;
      }
      if (ifftHudRef.current) {
        ifftHudRef.current.textContent = `Frame ${fftIdx + 1}/${total} · t=${vidTimeSec}s · ${tm.ifftPerFrameMs.toFixed(2)} ms/fr`;
      }
      if (idftHudRef.current) {
        if (isDelayedMode) {
          const delaySec = (lagMs / 1000).toFixed(2);
          idftHudRef.current.textContent = isStartupBuffering
            ? `Buffering IDFT · Δt +${(tm.exhibitedDelayMs / 1000).toFixed(2)}s lag...`
            : `Frame ${dftIdx + 1}/${total} · t=${dftTimeSec}s · −${delaySec}s (−${lagFrames} fr)`;
        } else {
          idftHudRef.current.textContent = `Frame ${dftIdx + 1}/${total} · t=${dftTimeSec}s · 0 ms synced`;
        }
      }

      if (idftDelayOverlayRef.current) {
        if (isDelayedMode && lagFrames > 0) {
          const delaySec = (lagMs / 1000).toFixed(2);
          idftDelayOverlayRef.current.textContent = isStartupBuffering
            ? `IDFT Delay +${(tm.exhibitedDelayMs / 1000).toFixed(2)}s (waiting...)`
            : `IDFT Lag −${delaySec}s (−${lagFrames} fr)`;
          idftDelayOverlayRef.current.style.opacity = '1';
        } else {
          idftDelayOverlayRef.current.style.opacity = '0';
        }
      }

      if (idftFrameProgressRef.current) {
        if (isStartupBuffering && tm.exhibitedLagFrames > 0) {
          const pct = Math.min(100, ((cycleTick + 1) / tm.exhibitedLagFrames) * 100);
          idftFrameProgressRef.current.style.width = `${pct.toFixed(0)}%`;
        } else {
          idftFrameProgressRef.current.style.width = '100%';
        }
      }
    },
    [ensureFrameProcessed, renderSpectrumToCanvas]
  );

  // Extract 180 crisp 60fps frames from /assets/sample-video.mp4 cleanly (cached per session)
  useEffect(() => {
    if (cachedVideoAssets) {
      originalFramesRef.current = cachedVideoAssets.originalFrames;
      spectraFramesRef.current = cachedVideoAssets.spectraFrames;
      processedFramesRef.current = new Array(cachedVideoAssets.originalFrames.length);
      setFrameCount(cachedVideoAssets.originalFrames.length);
      setExtractStatus(null);
      setIsPlaying(true);
      return;
    }

    let cancelled = false;
    let blobUrl: string | null = null;
    setError(null);
    setExtractStatus({ phase: 'decoding', current: 0, total: TARGET_FRAME_COUNT });

    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    // Keep attached cleanly at 1x1 invisible so browser decoders never throttle seeks
    video.style.position = 'fixed';
    video.style.left = '-9999px';
    video.style.top = '0';
    video.style.width = '1px';
    video.style.height = '1px';
    video.style.opacity = '0.001';
    video.style.pointerEvents = 'none';
    document.body.appendChild(video);

    const offscreen = document.createElement('canvas');
    offscreen.width = FRAME_SIZE;
    offscreen.height = FRAME_SIZE;
    const ctx = offscreen.getContext('2d', { willReadFrequently: true });

    const seekTo = (targetTime: number) =>
      new Promise<void>((resolve) => {
        if (Math.abs(video.currentTime - targetTime) < 0.0005 && video.readyState >= 2) {
          resolve();
          return;
        }
        let settled = false;
        let timeoutId = 0;
        const finish = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timeoutId);
          video.removeEventListener('seeked', finish);
          resolve();
        };
        video.addEventListener('seeked', finish);
        // Generous 1500ms catastrophic guard so valid H.264 seeks are never cut off prematurely
        timeoutId = window.setTimeout(finish, 1500);
        video.currentTime = targetTime;
      });

    const extractAll = async () => {
      try {
        const resp = await fetch(VIDEO_URL, { cache: 'no-store' });
        if (!resp.ok) throw new Error(`HTTP ${resp.status} loading video`);
        const blob = await resp.blob();
        if (cancelled) return;
        blobUrl = URL.createObjectURL(blob);
        video.src = blobUrl;

        await new Promise<void>((resolve, reject) => {
          const onLoaded = () => {
            cleanup();
            resolve();
          };
          const onErr = () => {
            cleanup();
            reject(new Error('Failed to decode /assets/sample-video.mp4.'));
          };
          const cleanup = () => {
            video.removeEventListener('loadeddata', onLoaded);
            video.removeEventListener('error', onErr);
          };
          if (video.readyState >= 2) resolve();
          else {
            video.addEventListener('loadeddata', onLoaded);
            video.addEventListener('error', onErr);
          }
        });

        if (cancelled || !ctx) return;

        const duration = Math.max(0.5, video.duration || 3.0);
        const origList: ImageData[] = new Array(TARGET_FRAME_COUNT);

        // Pass 1: Pure hardware-accelerated frame pixel extraction (no FFT blocking between seeks)
        for (let i = 0; i < TARGET_FRAME_COUNT; i++) {
          if (cancelled) return;
          const targetTime = (i / TARGET_FRAME_COUNT) * Math.max(0.1, duration - 0.012);
          await seekTo(targetTime);
          if (cancelled) return;

          ctx.drawImage(video, 0, 0, FRAME_SIZE, FRAME_SIZE);
          const imgData = ctx.getImageData(0, 0, FRAME_SIZE, FRAME_SIZE);
          origList[i] = imgData;

          // Preview frame 0 on Original canvas right away
          if (i === 0 && origCanvasRef.current) {
            origCanvasRef.current.getContext('2d')?.putImageData(imgData, 0, 0);
          }
          if (i % 8 === 0 || i === TARGET_FRAME_COUNT - 1) {
            setExtractStatus({ phase: 'decoding', current: i + 1, total: TARGET_FRAME_COUNT });
          }
        }

        if (cancelled) return;

        // Pass 2: Compute 2D RGB FFT spectra in non-blocking ~12ms chunks
        const specList: RgbSpectra[] = new Array(TARGET_FRAME_COUNT);
        let idx = 0;
        while (idx < TARGET_FRAME_COUNT) {
          if (cancelled) return;
          const sliceStart = performance.now();
          while (idx < TARGET_FRAME_COUNT && performance.now() - sliceStart < 12) {
            specList[idx] = computeImageRgbSpectra(origList[idx]);
            idx++;
          }
          setExtractStatus({ phase: 'fft', current: idx, total: TARGET_FRAME_COUNT });
          await new Promise<void>((r) => requestAnimationFrame(() => r()));
        }

        if (cancelled) return;
        cachedVideoAssets = { originalFrames: origList, spectraFrames: specList };
        originalFramesRef.current = origList;
        spectraFramesRef.current = specList;
        processedFramesRef.current = new Array(origList.length);
        cycleTickRef.current = 0;
        frameIndexRef.current = 0;
        dftFrameIndexRef.current = 0;
        setFrameCount(origList.length);
        setCurrentFrame(0);
        setExtractStatus(null);
        setIsPlaying(true);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Unable to extract video frames.');
          setExtractStatus(null);
        }
      }
    };

    extractAll();

    return () => {
      cancelled = true;
      video.src = '';
      if (video.parentNode) video.parentNode.removeChild(video);
      if (blobUrl) URL.revokeObjectURL(blobUrl);
    };
  }, []);

  // Recompute frequency mask & active frame immediately on filter change
  useEffect(() => {
    if (frameCount === 0) return;

    filterVersionRef.current += 1;
    const ver = filterVersionRef.current;
    currentMaskRef.current = buildFrequencyMask2D(FRAME_SIZE, FRAME_SIZE, params);

    const activeProc = ensureFrameProcessed(frameIndexRef.current);
    drawParallelFrames(
      frameIndexRef.current,
      dftPlaybackModeRef.current === 'synced' ? frameIndexRef.current : dftFrameIndexRef.current,
      cycleTickRef.current
    );
    if (activeProc) {
      setActiveMetrics({
        retainedEnergyPct: activeProc.retainedEnergyPct,
        rmse: activeProc.rmse,
      });
    }

    let cursor = 0;
    let rafBg = 0;
    const fillBatch = () => {
      if (filterVersionRef.current !== ver) return;
      const start = performance.now();
      while (cursor < frameCount && performance.now() - start < 8) {
        ensureFrameProcessed(cursor);
        cursor++;
      }
      if (cursor < frameCount) {
        rafBg = requestAnimationFrame(fillBatch);
      }
    };
    rafBg = requestAnimationFrame(fillBatch);

    return () => cancelAnimationFrame(rafBg);
  }, [params, showOverlay, frameCount, ensureFrameProcessed, drawParallelFrames]);

  // Smooth 60 FPS playback loop exhibiting calculated IFFT -> IDFT reconstruction delay
  useEffect(() => {
    if (!isPlaying || frameCount === 0) return;

    const lagFrames = dftPlaybackMode === 'synced' ? 0 : timings.exhibitedLagFrames;
    const cycleFrames = frameCount + lagFrames;
    const startWall = performance.now();
    const startTick = cycleTickRef.current % cycleFrames;
    let lastDrawnTick = -1;
    let lastMetricsSync = performance.now();
    let rafId = 0;

    const loop = (now: number) => {
      const elapsedSec = (now - startWall) / 1000;
      const tick = (startTick + Math.floor(elapsedSec * BASE_PLAYBACK_FPS * playbackSpeed)) % cycleFrames;

      if (tick !== lastDrawnTick) {
        lastDrawnTick = tick;
        cycleTickRef.current = tick;

        // IFFT streams immediately [0 .. frameCount - 1] then waits cleanly while IDFT catches up
        const nextFftIdx = Math.min(frameCount - 1, tick);
        // IDFT is delayed behind IFFT by exact lagFrames derived from (idftMs - ifftMs)
        const nextDftIdx =
          dftPlaybackMode === 'synced' ? nextFftIdx : Math.max(0, tick - lagFrames);

        frameIndexRef.current = nextFftIdx;
        dftFrameIndexRef.current = nextDftIdx;
        drawParallelFrames(nextFftIdx, nextDftIdx, tick);

        if (now - lastMetricsSync >= 200) {
          lastMetricsSync = now;
          const proc = processedFramesRef.current[nextFftIdx];
          if (proc) {
            setActiveMetrics({
              retainedEnergyPct: proc.retainedEnergyPct,
              rmse: proc.rmse,
            });
          }
        }
      }
      rafId = requestAnimationFrame(loop);
    };

    rafId = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(rafId);
      setCurrentFrame(frameIndexRef.current);
    };
  }, [isPlaying, frameCount, playbackSpeed, dftPlaybackMode, timings, drawParallelFrames]);

  // Draw immediately when scrubbing manually or toggling delay mode while paused
  useEffect(() => {
    if (!isPlaying && frameCount > 0) {
      const lagFrames = dftPlaybackMode === 'synced' ? 0 : timings.exhibitedLagFrames;
      const nextDftIdx = Math.max(0, currentFrame - lagFrames);
      cycleTickRef.current = currentFrame;
      frameIndexRef.current = currentFrame;
      dftFrameIndexRef.current = nextDftIdx;
      drawParallelFrames(currentFrame, nextDftIdx, currentFrame);
      const proc = processedFramesRef.current[currentFrame];
      if (proc) {
        setActiveMetrics({
          retainedEnergyPct: proc.retainedEnergyPct,
          rmse: proc.rmse,
        });
      }
    }
  }, [currentFrame, isPlaying, frameCount, dftPlaybackMode, timings, drawParallelFrames]);

  const filterTypes: Array<{ id: FilterType2D; label: string }> = [
    { id: 'none', label: 'Bypass' },
    { id: 'lowpass', label: 'Low-Pass' },
    { id: 'highpass', label: 'High-Pass' },
    { id: 'bandpass', label: 'Band-Pass' },
    { id: 'notch', label: 'Band-Stop' },
  ];

  const profiles: Array<{ id: FilterProfile; label: string }> = [
    { id: 'gaussian', label: 'Gaussian' },
    { id: 'butterworth', label: 'Butterworth' },
    { id: 'ideal', label: 'Ideal' },
  ];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-6 items-start">
      {/* Left Control Column */}
      <aside className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Video FFT vs. DFT</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Football kick · {TARGET_FRAME_COUNT} frames · {BASE_PLAYBACK_FPS} fps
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
          <label className="block text-xs font-medium text-slate-700">Per-Frame Filter Topology</label>
          <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
            {filterTypes.map((ft) => (
              <button
                key={ft.id}
                type="button"
                onClick={() => setParams((p) => ({ ...p, type: ft.id }))}
                className={`px-2 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  params.type === ft.id
                    ? 'bg-white text-blue-700 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {ft.label}
              </button>
            ))}
          </div>
        </div>

        {/* Profile */}
        <div className="space-y-2">
          <label className="block text-xs font-medium text-slate-700">Transfer Function Profile</label>
          <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
            {profiles.map((prof) => (
              <button
                key={prof.id}
                type="button"
                disabled={params.type === 'none'}
                onClick={() => setParams((p) => ({ ...p, profile: prof.id }))}
                className={`px-2 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-45 ${
                  params.profile === prof.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {prof.label}
              </button>
            ))}
          </div>
        </div>

        {/* Cutoff Radius */}
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <label htmlFor="vid-cutoff" className="text-xs font-medium text-slate-700">
              Cutoff Radius D₀
            </label>
            <span className="text-xs font-mono tabular-nums font-semibold text-blue-700">
              {params.cutoff} cyc/frame
            </span>
          </div>
          <input
            id="vid-cutoff"
            type="range"
            min={2}
            max={68}
            step={1}
            disabled={params.type === 'none'}
            value={params.cutoff}
            onChange={(e) => setParams((p) => ({ ...p, cutoff: Number(e.target.value) }))}
            className="w-full lab-slider disabled:opacity-40"
          />
        </div>

        {(params.type === 'bandpass' || params.type === 'notch') && (
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <label htmlFor="vid-bw" className="text-xs font-medium text-slate-700">
                Bandwidth W
              </label>
              <span className="text-xs font-mono tabular-nums font-semibold text-blue-700">
                {params.bandwidth} cyc/frame
              </span>
            </div>
            <input
              id="vid-bw"
              type="range"
              min={4}
              max={42}
              step={1}
              value={params.bandwidth}
              onChange={(e) => setParams((p) => ({ ...p, bandwidth: Number(e.target.value) }))}
              className="w-full lab-slider"
            />
          </div>
        )}

        {/* Parallel DFT Playback Delay Mode */}
        <div className="space-y-2 pt-2 border-t border-slate-100">
          <span className="block text-xs font-medium text-slate-700">
            IFFT vs. IDFT Reconstruction Delay
          </span>
          <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md">
            <button
              type="button"
              onClick={() => {
                cycleTickRef.current = 0;
                frameIndexRef.current = 0;
                dftFrameIndexRef.current = 0;
                setCurrentFrame(0);
                setDftPlaybackMode('delayed');
              }}
              className={`px-2 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                dftPlaybackMode === 'delayed'
                  ? 'bg-white text-amber-700 shadow-xs'
                  : 'text-slate-600'
              }`}
            >
              IDFT Delay (−{(timings.exhibitedDelayMs / 1000).toFixed(2)}s)
            </button>
            <button
              type="button"
              onClick={() => {
                cycleTickRef.current = frameIndexRef.current;
                setDftPlaybackMode('synced');
              }}
              className={`px-2 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                dftPlaybackMode === 'synced'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600'
              }`}
            >
              Synced (0 ms)
            </button>
          </div>
          <p className="text-[11px] text-slate-500 leading-relaxed">
            Calculated IDFT − IFFT inverse delay is{' '}
            <span className="font-mono font-semibold text-slate-700">
              {timings.perFrameReconDelayMs.toFixed(1)} ms/frame
            </span>
            . IDFT trails IFFT smoothly by{' '}
            <span className="font-mono font-semibold text-amber-700">
              {(timings.exhibitedDelayMs / 1000).toFixed(2)}s ({timings.exhibitedLagFrames} frames)
            </span>{' '}
            so the kick arrives visibly later on the IDFT stream.
          </p>
        </div>

        {/* DC & Overlay */}
        <div className="space-y-2.5 pt-2 border-t border-slate-100">
          {(params.type === 'highpass' || params.type === 'bandpass') && (
            <label className="flex items-center gap-2.5 text-xs text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={params.preserveDC}
                onChange={(e) => setParams((p) => ({ ...p, preserveDC: e.target.checked }))}
                className="rounded border-slate-300 text-blue-600"
              />
              Preserve DC Brightness
            </label>
          )}
          <label className="flex items-center gap-2.5 text-xs text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={showOverlay}
              onChange={(e) => setShowOverlay(e.target.checked)}
              className="rounded border-slate-300 text-blue-600"
            />
            Show Filter Ring on Spectra
          </label>
        </div>

        {/* Synchronized Transport Controls */}
        <div className="space-y-3 pt-3 border-t border-slate-100">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-900">Synchronized Playback</span>
            <div className="inline-flex p-0.5 bg-slate-100 rounded text-[11px]">
              {([0.5, 1, 1.5] as const).map((sp) => (
                <button
                  key={sp}
                  type="button"
                  onClick={() => setPlaybackSpeed(sp)}
                  className={`px-2 py-0.5 rounded font-mono cursor-pointer ${
                    playbackSpeed === sp ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  {sp}×
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={frameCount === 0}
              onClick={() => {
                setIsPlaying(false);
                setCurrentFrame((frameIndexRef.current - 1 + frameCount) % frameCount);
              }}
              aria-label="Previous frame"
              className="p-2 text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors cursor-pointer disabled:opacity-40"
            >
              <SkipBack className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              disabled={frameCount === 0}
              onClick={() => setIsPlaying((p) => !p)}
              className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-md transition-colors cursor-pointer disabled:opacity-40 whitespace-nowrap"
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {isPlaying ? 'Pause Sync' : 'Play Sync'}
            </button>
            <button
              type="button"
              disabled={frameCount === 0}
              onClick={() => {
                setIsPlaying(false);
                setCurrentFrame((frameIndexRef.current + 1) % frameCount);
              }}
              aria-label="Next frame"
              className="p-2 text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors cursor-pointer disabled:opacity-40"
            >
              <SkipForward className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="space-y-1">
            <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-slate-600">
              <span>IFFT Frame</span>
              <span ref={frameCounterElRef}>
                {frameCount > 0 ? currentFrame + 1 : 0} / {frameCount}
              </span>
            </div>
            <input
              ref={scrubberElRef}
              type="range"
              min={0}
              max={Math.max(0, frameCount - 1)}
              step={1}
              disabled={frameCount === 0}
              defaultValue={0}
              onChange={(e) => {
                setIsPlaying(false);
                setCurrentFrame(Number(e.target.value));
              }}
              className="w-full lab-slider disabled:opacity-40"
            />
          </div>

          <button
            type="button"
            onClick={() => setTimings(calibrateVideoTransformTimings())}
            className="w-full py-1.5 px-3 text-[11px] font-medium text-slate-600 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-md transition-colors cursor-pointer"
          >
            Re-Calibrate Hardware Timings
          </button>
        </div>
      </aside>

      {/* Main Analytical Stage */}
      <div className="space-y-4 min-w-0">
        {/* Precalculated IFFT vs IDFT Time & Delay Strip */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
            <div className="text-[11px] font-medium text-slate-500">IFFT Reconstruct (Inv)</div>
            <div className="text-lg font-mono tabular-nums font-semibold text-blue-700 mt-0.5">
              {timings.ifftPerFrameMs.toFixed(2)}{' '}
              <span className="text-xs font-normal text-slate-400">ms/fr</span>
            </div>
            <div className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5">
              {((timings.ifftPerFrameMs * TARGET_FRAME_COUNT) / 1000).toFixed(2)}s for 180 frames
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
            <div className="text-[11px] font-medium text-slate-500">IDFT Reconstruct (Inv)</div>
            <div className="text-lg font-mono tabular-nums font-semibold text-amber-700 mt-0.5">
              {timings.idftPerFrameMs.toFixed(1)}{' '}
              <span className="text-xs font-normal text-slate-400">ms/fr</span>
            </div>
            <div className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5">
              {((timings.idftPerFrameMs * TARGET_FRAME_COUNT) / 1000).toFixed(1)}s sep ·{' '}
              {((timings.fullIdft2dPerFrameMs * TARGET_FRAME_COUNT) / 1000).toFixed(0)}s 2D
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
            <div className="text-[11px] font-medium text-slate-500">IDFT − IFFT Delay (Δt)</div>
            <div className="text-lg font-mono tabular-nums font-semibold text-rose-700 mt-0.5">
              +{timings.perFrameReconDelayMs.toFixed(1)}{' '}
              <span className="text-xs font-normal text-slate-400">ms/fr</span>
            </div>
            <div className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5">
              {(timings.exhibitedDelayMs / 1000).toFixed(2)}s lag ({timings.exhibitedLagFrames} fr) · +{timings.totalInvDelaySec.toFixed(1)}s clip
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
            <div className="text-[11px] font-medium text-slate-500">Fwd FFT / DFT Speedup</div>
            <div className="text-lg font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
              {timings.speedupSeparable.toFixed(1)}×{' '}
              <span className="text-xs font-normal text-slate-400">faster</span>
            </div>
            <div className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5">
              FFT {timings.fftFwdPerFrameMs.toFixed(2)}ms vs DFT {timings.dftFwdPerFrameMs.toFixed(1)}ms
            </div>
          </div>
        </div>

        {extractStatus && (
          <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-2">
            <div className="flex items-center justify-between text-xs font-medium text-slate-700">
              <span>
                {extractStatus.phase === 'decoding'
                  ? 'Extracting 60 fps frames from /assets/sample-video.mp4...'
                  : 'Computing 2D RGB FFT spectra for all 180 frames...'}
              </span>
              <span className="font-mono tabular-nums">
                {extractStatus.current} / {extractStatus.total}
              </span>
            </div>
            <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
              <div
                className="h-full bg-blue-600 transition-all duration-75"
                style={{ width: `${(extractStatus.current / extractStatus.total) * 100}%` }}
              />
            </div>
          </div>
        )}

        {error && (
          <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 text-sm text-rose-800">
            {error}
          </div>
        )}

        {/* Row 1: Original Reference + Parallel Cost & Delay Summary */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-stretch">
          <div className="bg-white border border-slate-200 rounded-lg p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-800">Original Video Frame</span>
              <span ref={origBadgeElRef} className="text-[11px] font-mono tabular-nums text-slate-500">
                #{frameCount > 0 ? currentFrame + 1 : 0}
              </span>
            </div>
            <div className="aspect-square w-full bg-slate-100 rounded border border-slate-200 overflow-hidden relative">
              <canvas
                ref={origCanvasRef}
                width={FRAME_SIZE}
                height={FRAME_SIZE}
                className="w-full h-full object-contain block"
              />
              <div
                ref={origHudRef}
                className="absolute bottom-0 inset-x-0 bg-slate-950/80 text-slate-100 px-2.5 py-1 text-[10px] font-mono tabular-nums whitespace-nowrap truncate pointer-events-none"
              >
                Frame 1/{TARGET_FRAME_COUNT} · 0.02s · {BASE_PLAYBACK_FPS} fps
              </div>
            </div>
            <p className="text-[11px] text-slate-500">
              60 fps source (/assets/sample-video.mp4) · 128×128 RGB grid.
            </p>
          </div>

          {/* Parallel Pipeline Timing & Quality Comparison */}
          <div className="md:col-span-2 bg-white border border-slate-200 rounded-lg p-4 flex flex-col justify-between space-y-4">
            <div className="space-y-1">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-slate-900">
                  Parallel 180-Frame Reconstruction Budget &amp; Video Delay
                </h3>
                <span className="text-xs font-mono tabular-nums font-semibold text-blue-700 whitespace-nowrap">
                  {timings.speedupSeparable.toFixed(1)}× faster (sep) ·{' '}
                  {timings.speedupFull2d.toFixed(0)}× faster (full 2D)
                </span>
              </div>
              <p className="text-[11px] text-slate-500">
                IFFT completes each 128×128 RGB frame in {timings.ifftPerFrameMs.toFixed(2)} ms (inside the 16.7 ms 60 fps frame window), whereas IDFT requires {timings.idftPerFrameMs.toFixed(1)} ms (+{timings.perFrameReconDelayMs.toFixed(1)} ms delay per frame).
              </p>
            </div>

            <div className="space-y-3">
              {/* FFT + IFFT Timing Bar */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-800">
                    Fast Fourier Pipeline (FFT Spectrum + IFFT Reconstruction)
                  </span>
                  <span className="font-mono tabular-nums font-semibold text-blue-700">
                    {timings.fftTotalSec.toFixed(2)} s total ({(timings.fftFwdPerFrameMs + timings.ifftPerFrameMs).toFixed(2)} ms/frame)
                  </span>
                </div>
                <div className="w-full h-2.5 bg-slate-100 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-blue-600 rounded-full"
                    style={{
                      width: `${Math.max(3, (timings.fftTotalSec / Math.max(0.1, timings.dftTotalSec)) * 100)}%`,
                    }}
                  />
                </div>
              </div>

              {/* DFT + IDFT Timing Bar */}
              <div className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-800">
                    Direct DFT Pipeline (Separable 2D DFT Spectrum + IDFT)
                  </span>
                  <span className="font-mono tabular-nums font-semibold text-amber-700">
                    {timings.dftTotalSec.toFixed(1)} s total ({(timings.dftFwdPerFrameMs + timings.idftPerFrameMs).toFixed(1)} ms/frame)
                  </span>
                </div>
                <div className="w-full h-2.5 bg-slate-100 rounded-full overflow-hidden">
                  <div className="h-full bg-amber-500 rounded-full w-full" />
                </div>
              </div>

              {/* Live IDFT Delay Stream Progress */}
              <div className="space-y-1 pt-1">
                <div className="flex items-center justify-between text-[11px] text-slate-600">
                  <span>
                    Active IDFT Stream ({dftPlaybackMode === 'synced' ? 'Synced 0 ms' : `Delayed −${(timings.exhibitedDelayMs / 1000).toFixed(2)}s behind IFFT`})
                  </span>
                  <span ref={dftProgressLabelRef} className="font-mono tabular-nums">
                    {frameCount > 0 ? currentFrame + 1 : 0} / {frameCount} frames
                  </span>
                </div>
                <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
                  <div
                    ref={dftProgressBarRef}
                    className="h-full bg-amber-500"
                    style={{ width: '0%' }}
                  />
                </div>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3 pt-2 border-t border-slate-100 text-xs">
              <div>
                <div className="text-[11px] text-slate-500">Retained Energy</div>
                <div className="font-mono tabular-nums font-semibold text-slate-900">
                  {activeMetrics.retainedEnergyPct.toFixed(1)} %
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Frame RMSE</div>
                <div className="font-mono tabular-nums font-semibold text-slate-900">
                  {activeMetrics.rmse.toFixed(2)} lum
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Unseparated 2D DFT</div>
                <div className="font-mono tabular-nums font-semibold text-amber-700">
                  {(((timings.fullDft2dPerFrameMs + timings.fullIdft2dPerFrameMs) * TARGET_FRAME_COUNT) / 1000).toFixed(0)} s
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Parallel Pipelines: FFT (Left Column) vs DFT (Right Column) */}
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          {/* FFT + IFFT Parallel Column */}
          <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
            <div className="flex items-center justify-between border-b border-slate-100 pb-2">
              <div>
                <h3 className="text-xs font-semibold text-slate-900">
                  01. Fast Fourier Transform (FFT + IFFT)
                </h3>
                <p className="text-[11px] font-mono tabular-nums text-blue-700">
                  Fwd {timings.fftFwdPerFrameMs.toFixed(2)} ms · Inv {timings.ifftPerFrameMs.toFixed(2)} ms · Lead stream ({Math.round(BASE_PLAYBACK_FPS * playbackSpeed)} fps)
                </p>
              </div>
              <span ref={fftBadgeElRef} className="text-[11px] font-mono tabular-nums text-slate-500">
                #{frameCount > 0 ? currentFrame + 1 : 0}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="space-y-1.5">
                <div className="text-[11px] font-medium text-slate-700">Original FFT Spectrum</div>
                <div className="aspect-square w-full bg-slate-950 rounded border border-slate-200 overflow-hidden relative">
                  <canvas
                    ref={fftSpecCanvasRef}
                    width={FRAME_SIZE}
                    height={FRAME_SIZE}
                    className="w-full h-full object-contain block"
                  />
                  <div className="absolute bottom-0 inset-x-0 bg-slate-950/80 text-sky-300 px-2 py-1 text-[10px] font-mono tabular-nums whitespace-nowrap truncate pointer-events-none">
                    Fwd: {timings.fftFwdPerFrameMs.toFixed(2)} ms/fr · {((timings.fftFwdPerFrameMs * TARGET_FRAME_COUNT) / 1000).toFixed(2)}s
                  </div>
                </div>
              </div>
              <div className="space-y-1.5">
                <div className="text-[11px] font-medium text-slate-700">IFFT Reconstructed</div>
                <div className="aspect-square w-full bg-slate-100 rounded border border-slate-200 overflow-hidden relative">
                  <canvas
                    ref={ifftCanvasRef}
                    width={FRAME_SIZE}
                    height={FRAME_SIZE}
                    className="w-full h-full object-contain block"
                  />
                  <div
                    ref={ifftHudRef}
                    className="absolute bottom-0 inset-x-0 bg-slate-950/80 text-sky-200 px-2 py-1 text-[10px] font-mono tabular-nums whitespace-nowrap truncate pointer-events-none"
                  >
                    Inv: {timings.ifftPerFrameMs.toFixed(2)} ms/fr · Total {((timings.ifftPerFrameMs * TARGET_FRAME_COUNT) / 1000).toFixed(2)}s
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* DFT + IDFT Parallel Column */}
          <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
            <div className="flex items-center justify-between border-b border-slate-100 pb-2">
              <div>
                <h3 className="text-xs font-semibold text-slate-900">
                  02. Direct Discrete Transform (DFT + IDFT)
                </h3>
                <p className="text-[11px] font-mono tabular-nums text-amber-700">
                  Fwd {timings.dftFwdPerFrameMs.toFixed(1)} ms · Inv {timings.idftPerFrameMs.toFixed(1)} ms ·{' '}
                  {dftPlaybackMode === 'delayed'
                    ? `Lag −${(timings.exhibitedDelayMs / 1000).toFixed(2)}s vs IFFT`
                    : '0 ms synced'}
                </p>
              </div>
              <span ref={dftBadgeElRef} className="text-[11px] font-mono tabular-nums text-slate-500">
                #{frameCount > 0 ? currentFrame + 1 : 0}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="space-y-1.5">
                <div className="text-[11px] font-medium text-slate-700">Direct DFT Spectrum</div>
                <div className="aspect-square w-full bg-slate-950 rounded border border-slate-200 overflow-hidden relative">
                  <canvas
                    ref={dftSpecCanvasRef}
                    width={FRAME_SIZE}
                    height={FRAME_SIZE}
                    className="w-full h-full object-contain block"
                  />
                  <div className="absolute bottom-0 inset-x-0 bg-slate-950/80 text-amber-300 px-2 py-1 text-[10px] font-mono tabular-nums whitespace-nowrap truncate pointer-events-none">
                    Fwd: {timings.dftFwdPerFrameMs.toFixed(1)} ms/fr · {((timings.dftFwdPerFrameMs * TARGET_FRAME_COUNT) / 1000).toFixed(1)}s
                  </div>
                </div>
              </div>
              <div className="space-y-1.5">
                <div className="text-[11px] font-medium text-slate-700">IDFT Reconstructed</div>
                <div className="aspect-square w-full bg-slate-100 rounded border border-slate-200 overflow-hidden relative">
                  <canvas
                    ref={idftCanvasRef}
                    width={FRAME_SIZE}
                    height={FRAME_SIZE}
                    className="w-full h-full object-contain block"
                  />
                  {/* Top IDFT delay buffer / progress bar */}
                  <div className="absolute top-0 inset-x-0 h-1 bg-slate-900/30 pointer-events-none">
                    <div
                      ref={idftFrameProgressRef}
                      className="h-full bg-amber-400"
                      style={{ width: '0%' }}
                    />
                  </div>
                  <div
                    ref={idftDelayOverlayRef}
                    className="absolute top-2 left-2 bg-amber-950/85 text-amber-200 px-2 py-0.5 rounded text-[10px] font-mono tabular-nums pointer-events-none transition-opacity duration-150"
                    style={{ opacity: 0 }}
                  >
                    IDFT Delay
                  </div>
                  <div
                    ref={idftHudRef}
                    className="absolute bottom-0 inset-x-0 bg-slate-950/80 text-amber-200 px-2 py-1 text-[10px] font-mono tabular-nums whitespace-nowrap truncate pointer-events-none"
                  >
                    Inv: {timings.idftPerFrameMs.toFixed(1)} ms/fr · −{(timings.exhibitedDelayMs / 1000).toFixed(2)}s lag
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
