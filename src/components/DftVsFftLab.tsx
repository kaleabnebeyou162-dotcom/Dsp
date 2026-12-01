import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Play, Pause, RotateCcw, SkipBack, SkipForward } from 'lucide-react';
import { fft1d } from '../lib/fft';

const N_STEPS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192] as const;

interface BenchmarkPoint {
  n: number;
  dftOps: number;
  fftOps: number;
  dftMs: number;
  fftMs: number;
  speedup: number;
}

/**
 * Genuine direct O(N^2) Discrete Fourier Transform for live browser timing comparison.
 */
function runDirectDft(reIn: Float64Array, imIn: Float64Array): { re: Float64Array; im: Float64Array } {
  const n = reIn.length;
  const reOut = new Float64Array(n);
  const imOut = new Float64Array(n);
  const twoPiOverN = (2 * Math.PI) / n;

  for (let k = 0; k < n; k++) {
    let sumRe = 0;
    let sumIm = 0;
    const baseAngle = twoPiOverN * k;
    for (let t = 0; t < n; t++) {
      const angle = baseAngle * t;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);
      const xr = reIn[t];
      const xi = imIn[t];
      sumRe += xr * cosA + xi * sinA;
      sumIm += xi * cosA - xr * sinA;
    }
    reOut[k] = sumRe;
    imOut[k] = sumIm;
  }
  return { re: reOut, im: imOut };
}

function measureBothAlgorithms(n: number): BenchmarkPoint {
  const srcRe = new Float64Array(n);
  const srcIm = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    srcRe[i] = Math.sin((2 * Math.PI * 3 * i) / n) + 0.5 * Math.cos((2 * Math.PI * 7 * i) / n);
  }

  const reps = n <= 64 ? 200 : n <= 256 ? 30 : n <= 1024 ? 4 : 1;

  const tDft0 = performance.now();
  for (let r = 0; r < reps; r++) {
    runDirectDft(srcRe, srcIm);
  }
  const dftMs = (performance.now() - tDft0) / reps;

  const fftReps = n <= 64 ? 1200 : n <= 256 ? 400 : n <= 1024 ? 100 : 25;
  const reFft = new Float64Array(n);
  const imFft = new Float64Array(n);
  const tFft0 = performance.now();
  for (let r = 0; r < fftReps; r++) {
    reFft.set(srcRe);
    imFft.fill(0);
    fft1d(reFft, imFft, false);
  }
  const fftMs = Math.max(0.0004, (performance.now() - tFft0) / fftReps);

  const dftOps = n * n;
  const fftOps = Math.round(n * Math.log2(n));

  return {
    n,
    dftOps,
    fftOps,
    dftMs,
    fftMs,
    speedup: fftMs > 1e-6 ? dftMs / fftMs : dftOps / fftOps,
  };
}

function bitReverseIndex(index: number, bits: number): number {
  let rev = 0;
  let x = index;
  for (let b = 0; b < bits; b++) {
    rev = (rev << 1) | (x & 1);
    x >>= 1;
  }
  return rev;
}

export const DftVsFftLab: React.FC = () => {
  const [stepIndex, setStepIndex] = useState(4); // N = 128
  const [isPlaying, setIsPlaying] = useState(true);
  const [loopScaling, setLoopScaling] = useState(true);
  const [speed, setSpeed] = useState<0.5 | 1 | 2>(1);
  const [targetFps, setTargetFps] = useState<30 | 60 | 120>(60);
  const [measuredFps, setMeasuredFps] = useState<number>(60);
  const [yScale, setYScale] = useState<'log' | 'linear' | 'fft-zoom'>('log');
  const [metricMode, setMetricMode] = useState<'measured' | 'operations'>('measured');
  const [benchmarks, setBenchmarks] = useState<BenchmarkPoint[]>([]);

  // Interactive focus for the Radix-2 Butterfly & Twiddle explorer (N=8 walkthrough)
  const [activeStage, setActiveStage] = useState<number>(1); // 1, 2, or 3
  const [manualTwiddleK, setManualTwiddleK] = useState<number | null>(null);

  // High-FPS animation phase state stored in refs for silky-smooth canvas drawing
  const animRef = useRef({
    subProgress: 0, // 0..1 within current N step
    flowPhase: 0, // continuous 0..1 high-FPS pulse flow
    twiddlePhase: 0, // continuous twiddle rotation
  });
  const [uiSubProgress, setUiSubProgress] = useState(0);

  const chartCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const matrixCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const butterflyCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const radixSplitCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const butterflyCellCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const twiddleCircleCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const currentN = N_STEPS[stepIndex];

  // Progressive live browser benchmarks up to stepIndex
  useEffect(() => {
    setBenchmarks((prev) => {
      if (prev.length > stepIndex) return prev;
      const next = [...prev];
      for (let i = prev.length; i <= stepIndex; i++) {
        next.push(measureBothAlgorithms(N_STEPS[i]));
      }
      return next;
    });
  }, [stepIndex]);

  const rerunBenchmarks = useCallback(() => {
    const fresh: BenchmarkPoint[] = [];
    for (let i = 0; i <= stepIndex; i++) {
      fresh.push(measureBothAlgorithms(N_STEPS[i]));
    }
    setBenchmarks(fresh);
  }, [stepIndex]);

  const activePoint = useMemo(() => {
    return (
      benchmarks[stepIndex] ?? {
        n: currentN,
        dftOps: currentN * currentN,
        fftOps: Math.round(currentN * Math.log2(currentN)),
        dftMs: 0,
        fftMs: 0,
        speedup: (currentN * currentN) / (currentN * Math.log2(currentN)),
      }
    );
  }, [benchmarks, stepIndex, currentN]);

  // Draw Main Complexity Chart (re-draws when benchmarks, stepIndex, or scale changes)
  const drawComplexityChart = useCallback(
    (subProg: number) => {
      const canvas = chartCanvasRef.current;
      if (!canvas) return;
      const dpr = window.devicePixelRatio || 1;
      const width = canvas.clientWidth || 720;
      const height = canvas.clientHeight || 240;
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.scale(dpr, dpr);

      const pad = { top: 24, right: 24, bottom: 34, left: 66 };
      const plotW = width - pad.left - pad.right;
      const plotH = height - pad.top - pad.bottom;

      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, width, height);

      const maxMeasuredDft = Math.max(1, ...benchmarks.map((b) => b.dftMs));
      const maxMeasuredFft = Math.max(0.02, ...benchmarks.map((b) => b.fftMs));
      const maxFftOps = Math.max(24, ...benchmarks.map((b) => b.fftOps));

      const maxVal =
        yScale === 'fft-zoom'
          ? metricMode === 'operations'
            ? maxFftOps * 1.15
            : maxMeasuredFft * 1.2
          : metricMode === 'operations'
          ? N_STEPS[N_STEPS.length - 1] ** 2
          : Math.max(maxMeasuredDft * 1.12, 2);
      const minVal =
        yScale === 'fft-zoom'
          ? 0
          : metricMode === 'operations'
          ? 16
          : 0.0005;

      const mapY = (val: number): number => {
        if (yScale === 'log') {
          const clamped = Math.max(minVal, val);
          const norm =
            (Math.log10(clamped) - Math.log10(minVal)) /
            Math.max(1e-6, Math.log10(maxVal) - Math.log10(minVal));
          return pad.top + plotH * (1 - Math.min(1, Math.max(0, norm)));
        }
        const norm = Math.min(1, Math.max(0, val / maxVal));
        return pad.top + plotH * (1 - norm);
      };

      const mapX = (idx: number): number => pad.left + (idx / (N_STEPS.length - 1)) * plotW;

      ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
      ctx.lineWidth = 1;
      ctx.font = '11px "IBM Plex Mono", monospace';
      ctx.fillStyle = '#94a3b8';

      for (let i = 0; i < N_STEPS.length; i++) {
        const x = mapX(i);
        ctx.beginPath();
        ctx.moveTo(x, pad.top);
        ctx.lineTo(x, pad.top + plotH);
        ctx.stroke();
        ctx.textAlign = 'center';
        ctx.fillText(`${N_STEPS[i]}`, x, height - 10);
      }

      for (let g = 0; g <= 4; g++) {
        const y = pad.top + (g / 4) * plotH;
        ctx.beginPath();
        ctx.moveTo(pad.left, y);
        ctx.lineTo(pad.left + plotW, y);
        ctx.stroke();

        let labelVal: number;
        if (yScale === 'log') {
          const logV =
            Math.log10(maxVal) - (g / 4) * (Math.log10(maxVal) - Math.log10(minVal));
          labelVal = Math.pow(10, logV);
        } else {
          labelVal = maxVal * (1 - g / 4);
        }
        ctx.textAlign = 'right';
        const label =
          metricMode === 'operations'
            ? labelVal >= 1e6
              ? `${(labelVal / 1e6).toFixed(1)}M`
              : labelVal >= 1e3
              ? `${(labelVal / 1e3).toFixed(0)}k`
              : `${labelVal.toFixed(0)}`
            : labelVal >= 10
            ? `${labelVal.toFixed(0)}ms`
            : labelVal >= 0.1
            ? `${labelVal.toFixed(2)}ms`
            : `${labelVal.toFixed(3)}ms`;
        ctx.fillText(label, pad.left - 8, y + 4);
      }

      // Smoothly advancing playhead beam
      const fracIdx = Math.min(N_STEPS.length - 1, stepIndex + subProg * 0.99);
      const beamX = mapX(stepIndex === N_STEPS.length - 1 ? stepIndex : fracIdx);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.32)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(beamX, pad.top);
      ctx.lineTo(beamX, pad.top + plotH);
      ctx.stroke();

      const count = Math.min(benchmarks.length, stepIndex + 1);
      if (count > 0) {
        if (yScale !== 'fft-zoom') {
          ctx.beginPath();
          for (let i = 0; i < count; i++) {
            const val = metricMode === 'operations' ? benchmarks[i].dftOps : benchmarks[i].dftMs;
            const x = mapX(i);
            const y = mapY(val);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.strokeStyle = '#f59e0b';
          ctx.lineWidth = 2.5;
          ctx.stroke();
        }

        ctx.beginPath();
        for (let i = 0; i < count; i++) {
          const val = metricMode === 'operations' ? benchmarks[i].fftOps : benchmarks[i].fftMs;
          const x = mapX(i);
          const y = mapY(val);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2.5;
        ctx.stroke();

        for (let i = 0; i < count; i++) {
          const x = mapX(i);
          const dftVal = metricMode === 'operations' ? benchmarks[i].dftOps : benchmarks[i].dftMs;
          const fftVal = metricMode === 'operations' ? benchmarks[i].fftOps : benchmarks[i].fftMs;
          const isCurrent = i === stepIndex;

          if (yScale !== 'fft-zoom') {
            ctx.fillStyle = '#f59e0b';
            ctx.beginPath();
            ctx.arc(x, mapY(dftVal), isCurrent ? 5.5 : 3, 0, Math.PI * 2);
            ctx.fill();
          }

          ctx.fillStyle = '#38bdf8';
          ctx.beginPath();
          ctx.arc(x, mapY(fftVal), isCurrent ? 5.5 : 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px "IBM Plex Mono", monospace';
      ctx.textAlign = 'right';
      ctx.fillText('Signal Length N (samples)', width - pad.right, height - 10);
      ctx.restore();
    },
    [benchmarks, stepIndex, yScale, metricMode]
  );

  // High-FPS Canvas Frame Renderer for ALL animated algorithmic stages
  const renderHighFpsVisuals = useCallback(
    (subProg: number, flowPhase: number, twiddlePhase: number) => {
      // 1. Direct DFT Matrix Sweep (O(N^2))
      if (matrixCanvasRef.current) {
        const canvas = matrixCanvasRef.current;
        const dpr = window.devicePixelRatio || 1;
        const width = canvas.clientWidth || 320;
        const height = canvas.clientHeight || 200;
        if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
          canvas.width = Math.round(width * dpr);
          canvas.height = Math.round(height * dpr);
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.save();
          ctx.scale(dpr, dpr);
          ctx.fillStyle = '#0f172a';
          ctx.fillRect(0, 0, width, height);

          const gridPx = Math.min(width - 32, height - 38);
          const ox = (width - gridPx) / 2;
          const oy = 12;

          const cells = Math.min(28, currentN);
          const cellSize = gridPx / cells;
          const totalCells = cells * cells;
          // Continuous smooth scan at high FPS
          const scanFrac = isPlaying ? (flowPhase * 1.0) % 1 : Math.min(1, subProg);
          const activeCells = scanFrac * totalCells;

          for (let r = 0; r < cells; r++) {
            for (let c = 0; c < cells; c++) {
              const idx = r * cells + c;
              const x = ox + c * cellSize;
              const y = oy + r * cellSize;
              const dist = activeCells - idx;

              if (dist >= 0 && dist < 4) {
                ctx.fillStyle = '#fef08a'; // Hot scanning beam head
              } else if (idx < activeCells) {
                ctx.fillStyle = '#d97706'; // Computed MAC cell
              } else {
                ctx.fillStyle = '#1e293b';
              }
              ctx.fillRect(x + 0.5, y + 0.5, Math.max(0.8, cellSize - 1), Math.max(0.8, cellSize - 1));
            }
          }

          ctx.strokeStyle = '#334155';
          ctx.strokeRect(ox, oy, gridPx, gridPx);

          ctx.fillStyle = '#cbd5e1';
          ctx.font = '11px "IBM Plex Mono", monospace';
          ctx.textAlign = 'center';
          ctx.fillText(
            `${currentN}×${currentN} MAC Grid = ${(currentN * currentN).toLocaleString()} ops`,
            width / 2,
            height - 8
          );
          ctx.restore();
        }
      }

      // 2. Full Multi-Stage Butterfly Network with High-FPS Flowing Data Packets
      if (butterflyCanvasRef.current) {
        const canvas = butterflyCanvasRef.current;
        const dpr = window.devicePixelRatio || 1;
        const width = canvas.clientWidth || 320;
        const height = canvas.clientHeight || 200;
        if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
          canvas.width = Math.round(width * dpr);
          canvas.height = Math.round(height * dpr);
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.save();
          ctx.scale(dpr, dpr);
          ctx.fillStyle = '#0f172a';
          ctx.fillRect(0, 0, width, height);

          const stages = Math.round(Math.log2(currentN));
          const lanes = Math.min(16, currentN);
          const visStages = Math.min(4, stages);
          const padX = 28;
          const padY = 16;
          const netW = width - padX * 2;
          const netH = height - padY - 28;

          const wavePos = (flowPhase * visStages * 1.4) % (visStages + 0.6);

          for (let s = 0; s < visStages; s++) {
            const x0 = padX + (s / visStages) * netW;
            const x1 = padX + ((s + 1) / visStages) * netW;
            const halfSpan = 1 << s;
            const stageLocal = wavePos - s;
            const stageLit = stageLocal >= 0;

            for (let i = 0; i < lanes; i++) {
              const y0 = padY + (i / (lanes - 1)) * netH;
              const partner = i ^ halfSpan;
              const y1 = padY + (partner / (lanes - 1)) * netH;

              ctx.strokeStyle = stageLit && stageLocal <= 1.2 ? 'rgba(56, 189, 248, 0.78)' : 'rgba(51, 65, 85, 0.9)';
              ctx.lineWidth = stageLit && stageLocal <= 1.2 ? 1.4 : 0.9;
              ctx.beginPath();
              ctx.moveTo(x0, y0);
              ctx.lineTo(x1, y0);
              if (partner < lanes) {
                ctx.moveTo(x0, y0);
                ctx.lineTo(x1, y1);
              }
              ctx.stroke();

              // Draw glowing packet moving smoothly along the wing at 60/120 FPS
              if (stageLocal >= 0 && stageLocal <= 1 && partner < lanes) {
                const px = x0 + (x1 - x0) * stageLocal;
                const pyCross = y0 + (y1 - y0) * stageLocal;
                ctx.fillStyle = i < partner ? '#38bdf8' : '#fbbf24';
                ctx.beginPath();
                ctx.arc(px, pyCross, 2.3, 0, Math.PI * 2);
                ctx.fill();
              }
            }
          }

          for (let s = 0; s <= visStages; s++) {
            const x = padX + (s / visStages) * netW;
            const active = Math.abs(wavePos - s) < 0.45;
            for (let i = 0; i < lanes; i++) {
              const y = padY + (i / (lanes - 1)) * netH;
              ctx.fillStyle = active ? '#7dd3fc' : '#475569';
              ctx.beginPath();
              ctx.arc(x, y, active ? 2.6 : 1.9, 0, Math.PI * 2);
              ctx.fill();
            }
          }

          ctx.fillStyle = '#cbd5e1';
          ctx.font = '11px "IBM Plex Mono", monospace';
          ctx.textAlign = 'center';
          ctx.fillText(
            `log₂(${currentN}) = ${stages} Stages · ${(currentN * stages).toLocaleString()} ops`,
            width / 2,
            height - 8
          );
          ctx.restore();
        }
      }

      // 3. Radix-2 Even/Odd & Bit-Reversal Splitter (8-point exact walkthrough)
      if (radixSplitCanvasRef.current) {
        const canvas = radixSplitCanvasRef.current;
        const dpr = window.devicePixelRatio || 1;
        const width = canvas.clientWidth || 320;
        const height = canvas.clientHeight || 240;
        if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
          canvas.width = Math.round(width * dpr);
          canvas.height = Math.round(height * dpr);
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.save();
          ctx.scale(dpr, dpr);
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(0, 0, width, height);

          const nDemo = 8;
          const bits = 3;
          const leftX = 56;
          const rightX = width - 56;
          const topY = 28;
          const rowSpan = (height - 48) / (nDemo - 1);

          // Column Headers
          ctx.font = '600 10px "IBM Plex Mono", monospace';
          ctx.fillStyle = '#64748b';
          ctx.textAlign = 'center';
          ctx.fillText('Natural Order', leftX, 14);
          ctx.fillText('Bit-Reversed Radix-2', rightX, 14);

          const pulseT = flowPhase % 1;

          for (let i = 0; i < nDemo; i++) {
            const rev = bitReverseIndex(i, bits);
            const y0 = topY + i * rowSpan;
            const y1 = topY + rev * rowSpan;
            const isEven = i % 2 === 0;
            const color = isEven ? '#0284c7' : '#d97706';

            // Smooth cubic bezier permutation routing
            const cpX = (leftX + rightX) / 2;
            ctx.strokeStyle = isEven ? 'rgba(2, 132, 199, 0.35)' : 'rgba(217, 119, 6, 0.35)';
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.moveTo(leftX + 18, y0);
            ctx.bezierCurveTo(cpX, y0, cpX, y1, rightX - 18, y1);
            ctx.stroke();

            // Animated travelling packet along cubic spline
            const t = (pulseT + i * 0.06) % 1;
            const omt = 1 - t;
            const px =
              omt * omt * omt * (leftX + 18) +
              3 * omt * omt * t * cpX +
              3 * omt * t * t * cpX +
              t * t * t * (rightX - 18);
            const py =
              omt * omt * omt * y0 +
              3 * omt * omt * t * y0 +
              3 * omt * t * t * y1 +
              t * t * t * y1;

            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(px, py, 3.2, 0, Math.PI * 2);
            ctx.fill();

            // Left index label: x[i] (bin)
            ctx.fillStyle = '#0f172a';
            ctx.font = '500 10px "IBM Plex Mono", monospace';
            ctx.textAlign = 'right';
            ctx.fillText(`x[${i}]`, leftX - 4, y0 + 3);
            ctx.fillStyle = color;
            ctx.textAlign = 'left';
            ctx.fillText(i.toString(2).padStart(3, '0'), leftX - 1, y0 + 3);

            // Right bit-reversed label
            ctx.fillStyle = color;
            ctx.textAlign = 'right';
            ctx.fillText(rev.toString(2).padStart(3, '0'), rightX - 1, y0 + 3);
            ctx.fillStyle = '#0f172a';
            ctx.textAlign = 'left';
            ctx.fillText(`x[${rev}]`, rightX + 3, y0 + 3);
          }

          // Parity bracket annotations on right
          ctx.font = '10px "Plus Jakarta Sans", sans-serif';
          ctx.fillStyle = '#0284c7';
          ctx.textAlign = 'center';
          ctx.fillText('Top half: Even indices', width / 2, height - 18);
          ctx.fillStyle = '#d97706';
          ctx.fillText('Bottom half: Odd indices', width / 2, height - 6);
          ctx.restore();
        }
      }

      // 4. Interactive Butterfly Wing Cell (A + W*B, A - W*B)
      if (butterflyCellCanvasRef.current) {
        const canvas = butterflyCellCanvasRef.current;
        const dpr = window.devicePixelRatio || 1;
        const width = canvas.clientWidth || 320;
        const height = canvas.clientHeight || 240;
        if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
          canvas.width = Math.round(width * dpr);
          canvas.height = Math.round(height * dpr);
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.save();
          ctx.scale(dpr, dpr);
          ctx.fillStyle = '#0f172a';
          ctx.fillRect(0, 0, width, height);

          const groupSize = 1 << activeStage; // 2, 4, or 8
          const halfGroup = groupSize >> 1;
          const kIdx =
            manualTwiddleK !== null
              ? manualTwiddleK % halfGroup
              : Math.floor(twiddlePhase * halfGroup) % halfGroup;
          const kFull = kIdx * (8 / groupSize); // Effective k in W_8^k

          const xIn = 58;
          const xTwiddle = 116;
          const xCrossEnd = width - 82;
          const xOut = width - 48;
          const yTop = 76;
          const yBot = height - 64;

          // Base butterfly wiring
          ctx.lineWidth = 2;
          // Top straight A -> +
          ctx.strokeStyle = '#38bdf8';
          ctx.beginPath();
          ctx.moveTo(xIn, yTop);
          ctx.lineTo(xOut, yTop);
          ctx.stroke();

          // Bottom straight B -> Twiddle -> -
          ctx.strokeStyle = '#f59e0b';
          ctx.beginPath();
          ctx.moveTo(xIn, yBot);
          ctx.lineTo(xOut, yBot);
          ctx.stroke();

          // Cross wings: A -> - and (W*B) -> +
          ctx.strokeStyle = 'rgba(56, 189, 248, 0.7)';
          ctx.beginPath();
          ctx.moveTo(xTwiddle, yTop);
          ctx.lineTo(xCrossEnd, yBot);
          ctx.stroke();

          ctx.strokeStyle = 'rgba(245, 158, 11, 0.85)';
          ctx.beginPath();
          ctx.moveTo(xTwiddle, yBot);
          ctx.lineTo(xCrossEnd, yTop);
          ctx.stroke();

          // High-FPS animated pulses traveling through butterfly wings
          const p = (flowPhase * 1.5) % 1;
          // Pulse along A
          const pAx = xIn + (xOut - xIn) * p;
          ctx.fillStyle = '#7dd3fc';
          ctx.beginPath();
          ctx.arc(pAx, yTop, 4, 0, Math.PI * 2);
          ctx.fill();

          // Pulse A diagonal down
          if (p >= 0.2 && p <= 0.85) {
            const dp = (p - 0.2) / 0.65;
            ctx.fillStyle = '#38bdf8';
            ctx.beginPath();
            ctx.arc(xTwiddle + (xCrossEnd - xTwiddle) * dp, yTop + (yBot - yTop) * dp, 3.8, 0, Math.PI * 2);
            ctx.fill();

            ctx.fillStyle = '#fbbf24';
            ctx.beginPath();
            ctx.arc(xTwiddle + (xCrossEnd - xTwiddle) * dp, yBot + (yTop - yBot) * dp, 3.8, 0, Math.PI * 2);
            ctx.fill();
          }

          // Pulse along B
          const pBx = xIn + (xOut - xIn) * p;
          ctx.fillStyle = '#fcd34d';
          ctx.beginPath();
          ctx.arc(pBx, yBot, 4, 0, Math.PI * 2);
          ctx.fill();

          // Twiddle factor badge on bottom leg
          ctx.fillStyle = '#1e293b';
          ctx.strokeStyle = '#f59e0b';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.roundRect(xTwiddle - 26, yBot - 14, 52, 28, 6);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = '#fef3c7';
          ctx.font = '600 11px "IBM Plex Mono", monospace';
          ctx.textAlign = 'center';
          ctx.fillText(`× W₈^${kFull}`, xTwiddle, yBot + 4);

          // Summation (+1) and Subtraction (-1) nodes
          const drawOpNode = (cx: number, cy: number, sym: string, accent: string) => {
            ctx.fillStyle = '#0f172a';
            ctx.strokeStyle = accent;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(cx, cy, 13, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = '#f8fafc';
            ctx.font = '700 14px "IBM Plex Mono", monospace';
            ctx.textAlign = 'center';
            ctx.fillText(sym, cx, cy + 5);
          };

          drawOpNode(xCrossEnd, yTop, '+', '#38bdf8');
          drawOpNode(xCrossEnd, yBot, '−', '#f59e0b');

          // Input & Output Labels
          ctx.font = '600 11px "IBM Plex Mono", monospace';
          ctx.fillStyle = '#e2e8f0';
          ctx.textAlign = 'right';
          ctx.fillText('A (Even)', xIn - 6, yTop + 4);
          ctx.fillText('B (Odd)', xIn - 6, yBot + 4);

          ctx.textAlign = 'left';
          ctx.fillStyle = '#7dd3fc';
          ctx.fillText('A + W·B', xOut + 4, yTop + 4);
          ctx.fillStyle = '#fcd34d';
          ctx.fillText('A − W·B', xOut + 4, yBot + 4);

          // Header formula summary
          ctx.fillStyle = '#94a3b8';
          ctx.font = '11px "IBM Plex Mono", monospace';
          ctx.textAlign = 'center';
          ctx.fillText(
            `Stage ${activeStage}: 1 Complex Multiply + 2 Adds → 2 Outputs`,
            width / 2,
            24
          );
          ctx.fillStyle = '#64748b';
          ctx.font = '10px "Plus Jakarta Sans", sans-serif';
          ctx.fillText(
            'Opposite signs (+ and −) share the exact same W·B product!',
            width / 2,
            height - 14
          );
          ctx.restore();
        }
      }

      // 5. Twiddle Factor Complex Unit Circle (W_8^k = e^{-i 2pi k / 8})
      if (twiddleCircleCanvasRef.current) {
        const canvas = twiddleCircleCanvasRef.current;
        const dpr = window.devicePixelRatio || 1;
        const width = canvas.clientWidth || 320;
        const height = canvas.clientHeight || 240;
        if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
          canvas.width = Math.round(width * dpr);
          canvas.height = Math.round(height * dpr);
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.save();
          ctx.scale(dpr, dpr);
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(0, 0, width, height);

          const cx = width * 0.44;
          const cy = height * 0.5;
          const r = Math.min(width * 0.3, height * 0.34);

          // Axes
          ctx.strokeStyle = '#e2e8f0';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(cx - r - 18, cy);
          ctx.lineTo(cx + r + 18, cy);
          ctx.moveTo(cx, cy - r - 18);
          ctx.lineTo(cx, cy + r + 18);
          ctx.stroke();

          // Unit circle
          ctx.strokeStyle = '#cbd5e1';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          ctx.stroke();

          // Smooth continuous rotating phasor + discrete N=8 roots of unity
          const groupSize = 1 << activeStage;
          const halfGroup = groupSize >> 1;
          const kIdx =
            manualTwiddleK !== null
              ? manualTwiddleK % halfGroup
              : Math.floor(twiddlePhase * halfGroup) % halfGroup;
          const kFull = kIdx * (8 / groupSize);
          const angle = -(2 * Math.PI * kFull) / 8;

          // Plot all 8 roots of unity on the circle
          for (let m = 0; m < 8; m++) {
            const a = -(2 * Math.PI * m) / 8;
            const px = cx + r * Math.cos(a);
            const py = cy - r * Math.sin(a); // canvas Y is down, so -sin puts -angle clockwise
            const isActive = m === kFull;
            const isOpp = m === (kFull + 4) % 8;

            ctx.fillStyle = isActive ? '#2563eb' : isOpp ? '#d97706' : '#94a3b8';
            ctx.beginPath();
            ctx.arc(px, py, isActive ? 5.5 : isOpp ? 4.5 : 3, 0, Math.PI * 2);
            ctx.fill();

            const lx = cx + (r + 14) * Math.cos(a);
            const ly = cy - (r + 14) * Math.sin(a);
            ctx.font = isActive ? '600 10px "IBM Plex Mono", monospace' : '10px "IBM Plex Mono", monospace';
            ctx.fillStyle = isActive ? '#1d4ed8' : isOpp ? '#b45309' : '#64748b';
            ctx.textAlign = 'center';
            ctx.fillText(`W^${m}`, lx, ly + 3);
          }

          // Active rotating vector + conjugate symmetry line
          const vx = cx + r * Math.cos(angle);
          const vy = cy - r * Math.sin(angle);
          ctx.strokeStyle = '#2563eb';
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(vx, vy);
          ctx.stroke();

          // Opposite symmetric -W vector
          const ox = cx - r * Math.cos(angle);
          const oy = cy + r * Math.sin(angle);
          ctx.strokeStyle = '#d97706';
          ctx.lineWidth = 1.5;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(ox, oy);
          ctx.stroke();
          ctx.setLineDash([]);

          // Real / Imaginary numerical coordinates panel
          const cosV = Math.cos(angle);
          const sinV = Math.sin(angle);
          ctx.textAlign = 'left';
          ctx.font = '600 11px "IBM Plex Mono", monospace';
          ctx.fillStyle = '#0f172a';
          const infoX = cx + r + 32;
          ctx.fillText(`W₈^${kFull}`, infoX, 48);
          ctx.font = '11px "IBM Plex Mono", monospace';
          ctx.fillStyle = '#1d4ed8';
          ctx.fillText(`Re: ${cosV >= 0 ? '+' : ''}${cosV.toFixed(3)}`, infoX, 72);
          ctx.fillText(`Im: ${sinV >= 0 ? '+' : ''}${sinV.toFixed(3)}i`, infoX, 90);
          ctx.fillStyle = '#b45309';
          ctx.font = '10px "IBM Plex Mono", monospace';
          ctx.fillText(`Sym: −W₈^${kFull} = W₈^${(kFull + 4) % 8}`, infoX, 118);

          ctx.fillStyle = '#64748b';
          ctx.font = '10px "Plus Jakarta Sans", sans-serif';
          ctx.textAlign = 'center';
          ctx.fillText('Re', cx + r + 14, cy - 6);
          ctx.fillText('Im', cx + 10, cy - r - 10);
          ctx.fillText('Unit circle symmetry halves unique sine/cosine lookups', width / 2, height - 10);
          ctx.restore();
        }
      }
    },
    [currentN, isPlaying, activeStage, manualTwiddleK]
  );

  // High-FPS Master Animation Loop (throttled precisely to targetFps: 30, 60, or 120 FPS)
  useEffect(() => {
    let rafId = 0;
    let lastRenderTime = performance.now();
    let lastFpsSampleTime = performance.now();
    let frameCounter = 0;

    const tick = (now: number) => {
      rafId = requestAnimationFrame(tick);

      const minInterval = targetFps >= 120 ? 0 : 1000 / targetFps;
      const elapsedSinceDraw = now - lastRenderTime;
      if (elapsedSinceDraw < minInterval * 0.92) {
        return;
      }

      const dt = Math.min(0.05, elapsedSinceDraw / 1000);
      lastRenderTime = now;

      // Track real achieved FPS
      frameCounter++;
      if (now - lastFpsSampleTime >= 500) {
        const fps = (frameCounter * 1000) / (now - lastFpsSampleTime);
        setMeasuredFps(Math.round(fps));
        frameCounter = 0;
        lastFpsSampleTime = now;
      }

      // Advance continuous smooth animation phases
      animRef.current.flowPhase = (animRef.current.flowPhase + dt * 0.55 * speed) % 1000;
      animRef.current.twiddlePhase = (animRef.current.twiddlePhase + dt * 0.38 * speed) % 1000;

      if (isPlaying) {
        animRef.current.subProgress += dt * 0.85 * speed;
        if (animRef.current.subProgress >= 1) {
          animRef.current.subProgress = 0;
          setStepIndex((prev) => {
            if (prev >= N_STEPS.length - 1) {
              if (loopScaling) return 0;
              setIsPlaying(false);
              return prev;
            }
            return prev + 1;
          });
        }
        setUiSubProgress(animRef.current.subProgress);
      }

      drawComplexityChart(animRef.current.subProgress);
      renderHighFpsVisuals(
        animRef.current.subProgress,
        animRef.current.flowPhase,
        animRef.current.twiddlePhase
      );
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [targetFps, speed, isPlaying, loopScaling, drawComplexityChart, renderHighFpsVisuals]);

  const handleRestart = () => {
    animRef.current.subProgress = 0;
    setStepIndex(0);
    setUiSubProgress(0);
    setIsPlaying(true);
  };

  const opsSavedPct = ((1 - activePoint.fftOps / activePoint.dftOps) * 100).toFixed(2);
  const maxTwiddleCount = 1 << (activeStage - 1);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-6 items-start">
      {/* Left Interactive Timeline & Parameter Deck */}
      <aside className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">DFT vs. FFT Simulator</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              High-FPS scaling &amp; Radix-2 mechanics
            </p>
          </div>
          <button
            type="button"
            onClick={handleRestart}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Replay
          </button>
        </div>

        {/* Interactive Timeline Controls */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-900">Animation Playback</span>
            <div className="inline-flex p-0.5 bg-slate-100 rounded text-[11px]">
              {([0.5, 1, 2] as const).map((sp) => (
                <button
                  key={sp}
                  type="button"
                  onClick={() => setSpeed(sp)}
                  className={`px-2 py-0.5 rounded font-mono cursor-pointer ${
                    speed === sp ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  {sp}×
                </button>
              ))}
            </div>
          </div>

          {/* Target Render FPS Selector */}
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-slate-700">Render Frame Rate</span>
            <div className="inline-flex p-0.5 bg-slate-100 rounded text-[11px]">
              {([30, 60, 120] as const).map((fps) => (
                <button
                  key={fps}
                  type="button"
                  onClick={() => setTargetFps(fps)}
                  className={`px-2 py-0.5 rounded font-mono cursor-pointer whitespace-nowrap ${
                    targetFps === fps ? 'bg-white text-blue-700 font-semibold shadow-xs' : 'text-slate-600'
                  }`}
                >
                  {fps} FPS
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={stepIndex === 0}
              onClick={() => {
                setIsPlaying(false);
                animRef.current.subProgress = 1;
                setStepIndex((i) => Math.max(0, i - 1));
              }}
              aria-label="Decrease N"
              className="p-2 text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors cursor-pointer disabled:opacity-40"
            >
              <SkipBack className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                if (!isPlaying && stepIndex >= N_STEPS.length - 1) {
                  handleRestart();
                } else {
                  setIsPlaying((p) => !p);
                }
              }}
              className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-md transition-colors cursor-pointer whitespace-nowrap"
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {isPlaying ? 'Pause' : 'Play Scaling'}
            </button>
            <button
              type="button"
              disabled={stepIndex >= N_STEPS.length - 1}
              onClick={() => {
                setIsPlaying(false);
                animRef.current.subProgress = 1;
                setStepIndex((i) => Math.min(N_STEPS.length - 1, i + 1));
              }}
              aria-label="Increase N"
              className="p-2 text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors cursor-pointer disabled:opacity-40"
            >
              <SkipForward className="w-3.5 h-3.5" />
            </button>
          </div>

          <label className="flex items-center justify-between text-xs text-slate-600 cursor-pointer pt-0.5">
            <span>Continuous Loop N = 8 → 8192</span>
            <input
              type="checkbox"
              checked={loopScaling}
              onChange={(e) => setLoopScaling(e.target.checked)}
              className="rounded border-slate-300 text-blue-600"
            />
          </label>

          {/* Scrubbable Sample Size N */}
          <div className="space-y-1.5 pt-1">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="n-scrubber" className="font-medium text-slate-700">
                Sample Size N
              </label>
              <span className="font-mono tabular-nums font-semibold text-blue-700">
                N = {currentN.toLocaleString()} (2^{Math.round(Math.log2(currentN))})
              </span>
            </div>
            <input
              id="n-scrubber"
              type="range"
              min={0}
              max={N_STEPS.length - 1}
              step={1}
              value={stepIndex}
              onChange={(e) => {
                setIsPlaying(false);
                animRef.current.subProgress = 1;
                setStepIndex(Number(e.target.value));
              }}
              className="w-full lab-slider"
            />
            <div className="flex justify-between text-[10px] font-mono text-slate-400">
              <span>8</span>
              <span>64</span>
              <span>1024</span>
              <span>8192</span>
            </div>
          </div>
        </div>

        {/* Radix-2, Butterfly & Twiddle Stage Controls */}
        <div className="space-y-3 pt-3 border-t border-slate-100">
          <div className="text-xs font-semibold text-slate-900">
            Butterfly &amp; Twiddle Explorer (N = 8)
          </div>
          <div className="space-y-1.5">
            <span className="block text-[11px] font-medium text-slate-600">Select Radix-2 Stage</span>
            <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
              {[1, 2, 3].map((st) => (
                <button
                  key={st}
                  type="button"
                  onClick={() => {
                    setActiveStage(st);
                    setManualTwiddleK(null);
                  }}
                  className={`px-2 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    activeStage === st ? 'bg-white text-blue-700 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  Stage {st}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-slate-600">Twiddle Index k</span>
              <button
                type="button"
                onClick={() => setManualTwiddleK(null)}
                className="text-blue-600 hover:underline font-medium cursor-pointer"
              >
                {manualTwiddleK === null ? 'Auto-Cycling' : 'Resume Auto'}
              </button>
            </div>
            <div className="flex flex-wrap gap-1">
              {Array.from({ length: maxTwiddleCount }, (_, k) => {
                const kFull = k * (8 / (1 << activeStage));
                return (
                  <button
                    key={k}
                    type="button"
                    onClick={() => setManualTwiddleK(k)}
                    className={`px-2 py-1 text-[11px] font-mono rounded border transition-colors cursor-pointer ${
                      manualTwiddleK === k
                        ? 'bg-blue-600 text-white border-blue-600'
                        : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                    }`}
                  >
                    W₈^{kFull}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Chart Display Toggles */}
        <div className="space-y-3 pt-3 border-t border-slate-100">
          <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md">
            <button
              type="button"
              onClick={() => setMetricMode('measured')}
              className={`px-2 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                metricMode === 'measured' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
              }`}
            >
              Time (ms)
            </button>
            <button
              type="button"
              onClick={() => setMetricMode('operations')}
              className={`px-2 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                metricMode === 'operations' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
              }`}
            >
              Operations
            </button>
          </div>

          <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
            <button
              type="button"
              onClick={() => setYScale('log')}
              className={`px-2 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                yScale === 'log' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
              }`}
            >
              Log₁₀
            </button>
            <button
              type="button"
              onClick={() => setYScale('linear')}
              className={`px-2 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                yScale === 'linear' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
              }`}
            >
              Linear
            </button>
            <button
              type="button"
              onClick={() => setYScale('fft-zoom')}
              className={`px-2 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                yScale === 'fft-zoom' ? 'bg-white text-blue-700 shadow-xs' : 'text-slate-600'
              }`}
            >
              FFT Zoom
            </button>
          </div>

          <button
            type="button"
            onClick={rerunBenchmarks}
            className="w-full py-2 px-3 text-xs font-medium text-slate-700 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-md transition-colors cursor-pointer"
          >
            Re-Benchmark in Browser
          </button>
        </div>
      </aside>

      {/* Main Analytical Stage */}
      <div className="space-y-4 min-w-0">
        {/* Quantitative Readout Strip */}
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
          <div className="bg-white border border-slate-200 rounded-lg px-3.5 py-3">
            <div className="text-[11px] font-medium text-slate-500">Direct DFT O(N²)</div>
            <div className="text-base font-mono tabular-nums font-semibold text-amber-700 mt-0.5">
              {activePoint.dftMs.toFixed(3)} <span className="text-xs font-normal text-slate-400">ms</span>
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg px-3.5 py-3">
            <div className="text-[11px] font-medium text-slate-500">Radix-2 FFT</div>
            <div className="text-base font-mono tabular-nums font-semibold text-blue-700 mt-0.5">
              {activePoint.fftMs.toFixed(4)} <span className="text-xs font-normal text-slate-400">ms</span>
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg px-3.5 py-3">
            <div className="text-[11px] font-medium text-slate-500">Measured Speedup</div>
            <div className="text-base font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
              {activePoint.speedup.toFixed(1)}× <span className="text-xs font-normal text-slate-400">faster</span>
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg px-3.5 py-3">
            <div className="text-[11px] font-medium text-slate-500">Work Saved</div>
            <div className="text-base font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
              {opsSavedPct} <span className="text-xs font-normal text-slate-400">%</span>
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg px-3.5 py-3 col-span-2 sm:col-span-1">
            <div className="text-[11px] font-medium text-slate-500">Live Render Rate</div>
            <div className="text-base font-mono tabular-nums font-semibold text-cyan-700 mt-0.5">
              {measuredFps} <span className="text-xs font-normal text-slate-400">FPS</span>
            </div>
          </div>
        </div>

        {/* 1. Animated Scaling Curve + Live Progress */}
        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-xs font-semibold text-slate-900">
                Computational Time Growth as Sample Size N Increases
              </h3>
              <p className="text-[11px] text-slate-500">
                Doubling N quadruples Direct DFT work (4×) while Radix-2 FFT adds only 1 butterfly stage.
              </p>
            </div>
            <div className="flex items-center gap-4 text-[11px]">
              <span className="inline-flex items-center gap-1.5 text-slate-600">
                <span className="w-3 h-0.5 bg-amber-500 inline-block" /> Direct DFT (N²)
              </span>
              <span className="inline-flex items-center gap-1.5 text-slate-600">
                <span className="w-3 h-0.5 bg-sky-400 inline-block" /> Radix-2 FFT (N log₂ N)
              </span>
            </div>
          </div>
          <div className="w-full h-56 rounded border border-slate-200 overflow-hidden bg-slate-900">
            <canvas ref={chartCanvasRef} className="w-full h-full block" />
          </div>
          <div className="w-full h-1 bg-slate-100 rounded-full overflow-hidden">
            <div
              className="h-full bg-blue-600"
              style={{
                width: `${((stepIndex + (isPlaying ? uiSubProgress : 1)) / N_STEPS.length) * 100}%`,
              }}
            />
          </div>
        </div>

        {/* 2. Radix-2, Butterfly & Twiddle Factor Deep-Dive Stage */}
        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
            <div>
              <h3 className="text-xs font-semibold text-slate-900">
                How Radix-2 FFT Works: Bit-Reversal Split, Butterfly Wing &amp; Twiddle Phasor
              </h3>
              <p className="text-[11px] text-slate-500">
                Interactive high-FPS visualization of how divide-and-conquer eliminates redundant O(N²) sine/cosine multiplies.
              </p>
            </div>
            <span className="text-[11px] font-mono text-slate-500">
              Active Stage {activeStage} · Group Size {1 << activeStage}
            </span>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
            {/* Panel A: Radix-2 Even/Odd Bit-Reversal */}
            <div className="border border-slate-200 rounded-md p-3 space-y-2 bg-slate-50/50">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-800">01. Radix-2 Parity Split</span>
                <span className="text-[10px] font-mono text-slate-500">N/2 Even + N/2 Odd</span>
              </div>
              <div className="w-full h-56 rounded border border-slate-200 overflow-hidden bg-white">
                <canvas ref={radixSplitCanvasRef} className="w-full h-full block" />
              </div>
              <p className="text-[11px] text-slate-600 leading-relaxed">
                Recursively splits inputs into even and odd pairs. Reversing the binary index bits places adjacent butterfly pairs side by side in memory.
              </p>
            </div>

            {/* Panel B: Butterfly Wing Cell */}
            <div className="border border-slate-200 rounded-md p-3 space-y-2 bg-slate-50/50">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-800">02. Butterfly Operation</span>
                <span className="text-[10px] font-mono text-slate-500">A ± W·B</span>
              </div>
              <div className="w-full h-56 rounded border border-slate-200 overflow-hidden bg-slate-900">
                <canvas ref={butterflyCellCanvasRef} className="w-full h-full block" />
              </div>
              <p className="text-[11px] text-slate-600 leading-relaxed">
                Multiplies odd element B by twiddle factor W once, then reuses W·B to compute both A + W·B and A − W·B simultaneously.
              </p>
            </div>

            {/* Panel C: Twiddle Factor Unit Circle */}
            <div className="border border-slate-200 rounded-md p-3 space-y-2 bg-slate-50/50">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-800">03. Twiddle Factor Phasor</span>
                <span className="text-[10px] font-mono text-slate-500">W_N^k = e^(-i2πk/N)</span>
              </div>
              <div className="w-full h-56 rounded border border-slate-200 overflow-hidden bg-white">
                <canvas ref={twiddleCircleCanvasRef} className="w-full h-full block" />
              </div>
              <p className="text-[11px] text-slate-600 leading-relaxed">
                Complex roots of unity around the unit circle. Opposite angles satisfy W_N^(k+N/2) = −W_N^k, cutting trig multiplications in half at every stage.
              </p>
            </div>
          </div>
        </div>

        {/* 3. Side-by-Side Live Race: Dense N x N Matrix vs Multi-Stage Butterfly Flow */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold text-slate-900">Direct DFT: Dense N×N Matrix Sweep</h3>
              <span className="text-[11px] font-mono tabular-nums text-amber-700">O(N²)</span>
            </div>
            <div className="w-full h-48 rounded border border-slate-200 overflow-hidden bg-slate-900">
              <canvas ref={matrixCanvasRef} className="w-full h-full block" />
            </div>
            <p className="text-[11px] text-slate-500">
              Each frequency bin k scans all N input samples from scratch, ignoring repeating unit-circle symmetry.
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold text-slate-900">Radix-2 FFT: Cascaded Butterfly Stages</h3>
              <span className="text-[11px] font-mono tabular-nums text-blue-700">O(N log₂ N)</span>
            </div>
            <div className="w-full h-48 rounded border border-slate-200 overflow-hidden bg-slate-900">
              <canvas ref={butterflyCanvasRef} className="w-full h-full block" />
            </div>
            <p className="text-[11px] text-slate-500">
              Signal packets traverse log₂(N) butterfly layers in lockstep, reusing shared intermediate sums across frequencies.
            </p>
          </div>
        </div>

        {/* 4. Measured Complexity Comparison Table */}
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-4 py-2.5 border-b border-slate-100 flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-900">Measured Browser Execution Benchmarks</span>
            <span className="text-[11px] font-mono text-slate-500">Step {stepIndex + 1} / {N_STEPS.length}</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="bg-slate-50 text-slate-500 border-b border-slate-200">
                  <th className="py-2 px-4 font-medium">N (Samples)</th>
                  <th className="py-2 px-4 font-medium">DFT Ops (N²)</th>
                  <th className="py-2 px-4 font-medium">FFT Ops (N log₂ N)</th>
                  <th className="py-2 px-4 font-medium">Measured DFT</th>
                  <th className="py-2 px-4 font-medium">Measured FFT</th>
                  <th className="py-2 px-4 font-medium">Speedup</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {benchmarks.map((b, idx) => (
                  <tr
                    key={b.n}
                    onClick={() => {
                      setIsPlaying(false);
                      animRef.current.subProgress = 1;
                      setStepIndex(idx);
                    }}
                    className={`cursor-pointer transition-colors ${
                      idx === stepIndex ? 'bg-blue-50/70' : 'hover:bg-slate-50/70'
                    }`}
                  >
                    <td className="py-1.5 px-4 font-semibold text-slate-900">{b.n}</td>
                    <td className="py-1.5 px-4 text-slate-600">{b.dftOps.toLocaleString()}</td>
                    <td className="py-1.5 px-4 text-slate-600">{b.fftOps.toLocaleString()}</td>
                    <td className="py-1.5 px-4 text-amber-700">{b.dftMs.toFixed(3)} ms</td>
                    <td className="py-1.5 px-4 text-blue-700">{b.fftMs.toFixed(4)} ms</td>
                    <td className="py-1.5 px-4 font-semibold text-slate-900">{b.speedup.toFixed(1)}×</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
