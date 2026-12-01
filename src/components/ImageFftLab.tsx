import React, { useEffect, useMemo, useRef, useState } from 'react';
import { RotateCcw, Crosshair, Eye, Layers } from 'lucide-react';
import {
  buildFrequencyMask2D,
  computeImageRgbSpectra,
  FilterParams2D,
  FilterProfile,
  FilterType2D,
  reconstructFromSpectra,
  renderSpectrumImageData,
  RgbSpectra,
} from '../lib/fft';

const GRID_SIZE = 256;
const IMAGE_URL = '/assets/sample-image.jpg';

const DEFAULT_PARAMS: FilterParams2D = {
  type: 'lowpass',
  profile: 'gaussian',
  cutoff: 28,
  bandwidth: 24,
  preserveDC: false,
};

interface ImageFftLabProps {
  resetSignal: number;
}

export const ImageFftLab: React.FC<ImageFftLabProps> = ({ resetSignal }) => {
  const [params, setParams] = useState<FilterParams2D>(DEFAULT_PARAMS);
  const [colormap, setColormap] = useState<'thermal' | 'grayscale'>('thermal');
  const [showOverlay, setShowOverlay] = useState(true);
  const [outputView, setOutputView] = useState<'reconstructed' | 'difference'>('reconstructed');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [probe, setProbe] = useState<{
    u: number;
    v: number;
    radius: number;
    gain: number;
    logMag: number;
  } | null>(null);

  const [metrics, setMetrics] = useState({
    retainedEnergyPct: 100,
    rmse: 0,
    computeMs: 0,
  });

  const originalCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const spectrumCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const outputCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const originalImageDataRef = useRef<ImageData | null>(null);
  const spectraRef = useRef<RgbSpectra | null>(null);
  const currentLogMagRef = useRef<Float32Array | null>(null);
  const currentMaskRef = useRef<Float32Array | null>(null);

  // Reset handler triggered by parent or local Reset button
  const handleReset = () => {
    setParams({
      type: 'none',
      profile: 'gaussian',
      cutoff: 28,
      bandwidth: 24,
      preserveDC: false,
    });
    setOutputView('reconstructed');
  };

  useEffect(() => {
    if (resetSignal > 0) {
      handleReset();
    }
  }, [resetSignal]);

  // Load the fixed built-in image asset ONCE and compute immutable 2D FFT spectra
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      try {
        const offscreen = document.createElement('canvas');
        offscreen.width = GRID_SIZE;
        offscreen.height = GRID_SIZE;
        const ctx = offscreen.getContext('2d');
        if (!ctx) throw new Error('Canvas 2D context unavailable');

        ctx.drawImage(img, 0, 0, GRID_SIZE, GRID_SIZE);
        const origData = ctx.getImageData(0, 0, GRID_SIZE, GRID_SIZE);
        originalImageDataRef.current = origData;

        // Draw immutable reference image
        if (originalCanvasRef.current) {
          const origCtx = originalCanvasRef.current.getContext('2d');
          origCtx?.putImageData(origData, 0, 0);
        }

        // Compute forward 2D RGB FFT once without altering original pixels
        spectraRef.current = computeImageRgbSpectra(origData);
        setLoading(false);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to initialize 2D FFT');
        setLoading(false);
      }
    };
    img.onerror = () => {
      if (!cancelled) {
        setError('Unable to load fixed image asset (/assets/sample-image.jpg).');
        setLoading(false);
      }
    };
    img.src = IMAGE_URL;

    return () => {
      cancelled = true;
    };
  }, []);

  // Re-run frequency masking + IFFT reconstruction whenever filter parameters change
  useEffect(() => {
    const spectra = spectraRef.current;
    const orig = originalImageDataRef.current;
    if (!spectra || !orig || loading) return;

    const t0 = performance.now();
    const mask = buildFrequencyMask2D(GRID_SIZE, GRID_SIZE, params);
    const result = reconstructFromSpectra(spectra, mask, params, orig.data);
    const elapsed = performance.now() - t0;

    currentLogMagRef.current = result.filteredLogMag;
    currentMaskRef.current = mask;

    // Render 2D Spectrum canvas
    if (spectrumCanvasRef.current) {
      const specCtx = spectrumCanvasRef.current.getContext('2d');
      if (specCtx) {
        const specImg = renderSpectrumImageData(
          result.filteredLogMag,
          result.maxLogMag,
          GRID_SIZE,
          GRID_SIZE,
          colormap,
          showOverlay && params.type !== 'none' ? mask : undefined
        );
        specCtx.putImageData(specImg, 0, 0);

        // Draw crisp spatial axis & passband ring overlay
        if (showOverlay) {
          const cx = GRID_SIZE / 2;
          const cy = GRID_SIZE / 2;
          specCtx.save();
          specCtx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
          specCtx.lineWidth = 1;
          specCtx.beginPath();
          specCtx.moveTo(cx, 0);
          specCtx.lineTo(cx, GRID_SIZE);
          specCtx.moveTo(0, cy);
          specCtx.lineTo(GRID_SIZE, cy);
          specCtx.stroke();

          if (params.type !== 'none') {
            specCtx.setLineDash([4, 3]);
            specCtx.strokeStyle =
              params.type === 'highpass' || params.type === 'notch'
                ? 'rgba(251, 191, 36, 0.92)'
                : 'rgba(56, 189, 248, 0.92)';
            specCtx.lineWidth = 1.5;

            if (params.type === 'bandpass' || params.type === 'notch') {
              const rIn = Math.max(1, params.cutoff - params.bandwidth * 0.5);
              const rOut = params.cutoff + params.bandwidth * 0.5;
              specCtx.beginPath();
              specCtx.arc(cx, cy, rIn, 0, Math.PI * 2);
              specCtx.stroke();
              specCtx.beginPath();
              specCtx.arc(cx, cy, rOut, 0, Math.PI * 2);
              specCtx.stroke();
            } else {
              specCtx.beginPath();
              specCtx.arc(cx, cy, params.cutoff, 0, Math.PI * 2);
              specCtx.stroke();
            }
          }
          specCtx.restore();
        }
      }
    }

    // Render IFFT Output or Residual Difference canvas
    if (outputCanvasRef.current) {
      const outCtx = outputCanvasRef.current.getContext('2d');
      if (outCtx) {
        if (outputView === 'reconstructed') {
          outCtx.putImageData(result.imageData, 0, 0);
        } else {
          const diffPixels = new Uint8ClampedArray(GRID_SIZE * GRID_SIZE * 4);
          const recon = result.imageData.data;
          const origPixels = orig.data;
          for (let i = 0; i < GRID_SIZE * GRID_SIZE; i++) {
            const p = i * 4;
            diffPixels[p] = Math.min(255, Math.abs(origPixels[p] - recon[p]) * 2);
            diffPixels[p + 1] = Math.min(255, Math.abs(origPixels[p + 1] - recon[p + 1]) * 2);
            diffPixels[p + 2] = Math.min(255, Math.abs(origPixels[p + 2] - recon[p + 2]) * 2);
            diffPixels[p + 3] = 255;
          }
          outCtx.putImageData(new ImageData(diffPixels, GRID_SIZE, GRID_SIZE), 0, 0);
        }
      }
    }

    setMetrics({
      retainedEnergyPct: result.retainedEnergyPct,
      rmse: result.rmse,
      computeMs: elapsed,
    });
  }, [params, colormap, showOverlay, outputView, loading]);

  const handleSpectrumHover = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = spectrumCanvasRef.current;
    const logMag = currentLogMagRef.current;
    const mask = currentMaskRef.current;
    if (!canvas || !logMag || !mask) return;

    const rect = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(GRID_SIZE - 1, Math.floor(((e.clientX - rect.left) / rect.width) * GRID_SIZE)));
    const y = Math.max(0, Math.min(GRID_SIZE - 1, Math.floor(((e.clientY - rect.top) / rect.height) * GRID_SIZE)));
    const u = x - GRID_SIZE / 2;
    const v = GRID_SIZE / 2 - y;
    const idx = y * GRID_SIZE + x;

    setProbe({
      u,
      v,
      radius: Math.hypot(u, v),
      gain: mask[idx],
      logMag: logMag[idx],
    });
  };

  const physicalExplanation = useMemo(() => {
    if (params.type === 'none') {
      return 'All spatial frequencies pass unmodified (H(u,v) = 1). Inverse 2D FFT reconstructs the exact original reference image.';
    }
    if (params.type === 'lowpass') {
      return `Low-pass filter passes radial frequencies D(u,v) ≤ ${params.cutoff} cycles/image, preserving broad lighting gradients while smoothing fine travertine textures and louver edges.`;
    }
    if (params.type === 'highpass') {
      return `High-pass filter suppresses frequencies below D₀ = ${params.cutoff} cycles/image, isolating crisp architectural edges, louver fins, and surface micro-textures${params.preserveDC ? ' with DC brightness preserved' : ' around a neutral mid-gray zero crossing'}.`;
    }
    if (params.type === 'bandpass') {
      return `Band-pass filter isolates an annular ring centered at D₀ = ${params.cutoff} cycles/image (width ${params.bandwidth}), extracting repeating periodic structures at that spatial scale.`;
    }
    return `Band-stop (notch) filter attenuates an annular frequency ring around D₀ = ${params.cutoff} cycles/image (width ${params.bandwidth}) while retaining both coarse structure and ultra-fine detail.`;
  }, [params]);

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
            <h2 className="text-sm font-semibold text-slate-900">2D Frequency Controls</h2>
            <p className="text-xs text-slate-500 mt-0.5">Fixed asset · 256×256 RGB separable FFT</p>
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
          <label className="block text-xs font-medium text-slate-700">Filter Topology</label>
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

        {/* Transfer Function Roll-off */}
        <div className="space-y-2">
          <label className="block text-xs font-medium text-slate-700">Transfer Function Profile</label>
          <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
            {profiles.map((prof) => (
              <button
                key={prof.id}
                type="button"
                disabled={params.type === 'none'}
                onClick={() => setParams((p) => ({ ...p, profile: prof.id }))}
                className={`px-2 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${
                  params.profile === prof.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {prof.label}
              </button>
            ))}
          </div>
          <p className="text-[11px] text-slate-500 leading-relaxed">
            Ideal brick-wall masks exhibit spatial Gibbs ringing; Gaussian and Butterworth roll off smoothly.
          </p>
        </div>

        {/* Cutoff Radius D0 */}
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <label htmlFor="img-cutoff" className="text-xs font-medium text-slate-700">
              Cutoff Radius D₀
            </label>
            <span className="text-xs font-mono tabular-nums font-semibold text-blue-700">
              {params.cutoff} cyc/img
            </span>
          </div>
          <input
            id="img-cutoff"
            type="range"
            min={2}
            max={140}
            step={1}
            disabled={params.type === 'none'}
            value={params.cutoff}
            onChange={(e) => setParams((p) => ({ ...p, cutoff: Number(e.target.value) }))}
            className="w-full lab-slider disabled:opacity-40"
          />
          <div className="flex items-center justify-between gap-1.5 pt-1">
            {[
              { label: 'Coarse (10)', val: 10 },
              { label: 'Mid (32)', val: 32 },
              { label: 'Fine (75)', val: 75 },
            ].map((preset) => (
              <button
                key={preset.val}
                type="button"
                disabled={params.type === 'none'}
                onClick={() => setParams((p) => ({ ...p, cutoff: preset.val }))}
                className="flex-1 py-1 px-2 text-[11px] font-mono tabular-nums text-slate-600 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded transition-colors disabled:opacity-40 cursor-pointer whitespace-nowrap"
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>

        {/* Bandwidth (for Band-Pass / Band-Stop) */}
        {(params.type === 'bandpass' || params.type === 'notch') && (
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <label htmlFor="img-bw" className="text-xs font-medium text-slate-700">
                Pass / Stop Bandwidth W
              </label>
              <span className="text-xs font-mono tabular-nums font-semibold text-blue-700">
                {params.bandwidth} cyc/img
              </span>
            </div>
            <input
              id="img-bw"
              type="range"
              min={4}
              max={80}
              step={1}
              value={params.bandwidth}
              onChange={(e) => setParams((p) => ({ ...p, bandwidth: Number(e.target.value) }))}
              className="w-full lab-slider"
            />
          </div>
        )}

        {/* Visualization & DC Options */}
        <div className="space-y-3 pt-2 border-t border-slate-100">
          {(params.type === 'highpass' || params.type === 'bandpass') && (
            <label className="flex items-start gap-2.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={params.preserveDC}
                onChange={(e) => setParams((p) => ({ ...p, preserveDC: e.target.checked }))}
                className="mt-0.5 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
              />
              <span className="text-xs text-slate-700 leading-snug">
                Preserve DC (0,0) Brightness
                <span className="block text-[11px] text-slate-500">
                  Off centers zero-mean edges at neutral gray; On retains image mean luminance.
                </span>
              </span>
            </label>
          )}

          <label className="flex items-center gap-2.5 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={showOverlay}
              onChange={(e) => setShowOverlay(e.target.checked)}
              className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
            />
            <span className="text-xs text-slate-700">Show Cutoff Overlay on Spectrum</span>
          </label>

          <div className="flex items-center justify-between pt-1">
            <span className="text-xs font-medium text-slate-700">Spectrum Palette</span>
            <div className="inline-flex p-0.5 bg-slate-100 rounded-md">
              <button
                type="button"
                onClick={() => setColormap('thermal')}
                className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                  colormap === 'thermal' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                }`}
              >
                Thermal
              </button>
              <button
                type="button"
                onClick={() => setColormap('grayscale')}
                className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                  colormap === 'grayscale' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                }`}
              >
                Grayscale
              </button>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Analytical Stage */}
      <div className="space-y-4 min-w-0">
        {/* Quantitative Readout Strip */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
            <div className="text-[11px] font-medium text-slate-500">Spatial Grid</div>
            <div className="text-lg font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
              256 × 256 <span className="text-xs font-normal text-slate-400">px</span>
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
            <div className="text-[11px] font-medium text-slate-500">Spectral Energy Kept</div>
            <div className="text-lg font-mono tabular-nums font-semibold text-blue-700 mt-0.5">
              {metrics.retainedEnergyPct.toFixed(2)} <span className="text-xs font-normal text-slate-400">%</span>
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
            <div className="text-[11px] font-medium text-slate-500">Spatial Delta RMSE</div>
            <div className="text-lg font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
              {metrics.rmse.toFixed(2)} <span className="text-xs font-normal text-slate-400">lum</span>
            </div>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
            <div className="text-[11px] font-medium text-slate-500">IFFT Latency</div>
            <div className="text-lg font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
              {metrics.computeMs.toFixed(1)} <span className="text-xs font-normal text-slate-400">ms</span>
            </div>
          </div>
        </div>

        {error && (
          <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 text-sm text-rose-800">
            {error}
          </div>
        )}

        {/* Three Synchronized Canvases */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {/* Original Reference */}
          <div className="bg-white border border-slate-200 rounded-lg p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-800">Original Reference</span>
              <span className="text-[11px] font-mono text-slate-500">Immutable Copy</span>
            </div>
            <div className="aspect-square w-full bg-slate-100 rounded border border-slate-200 overflow-hidden relative">
              <canvas
                ref={originalCanvasRef}
                width={GRID_SIZE}
                height={GRID_SIZE}
                className="w-full h-full object-contain block"
              />
              {loading && (
                <div className="absolute inset-0 flex items-center justify-center bg-slate-100/80 text-xs font-mono text-slate-600">
                  Loading asset...
                </div>
              )}
            </div>
            <p className="text-[11px] text-slate-500">
              Source spatial domain I(x, y) loaded from /assets/sample-image.jpg.
            </p>
          </div>

          {/* 2D FFT Magnitude Spectrum */}
          <div className="bg-white border border-slate-200 rounded-lg p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-800 inline-flex items-center gap-1.5">
                <Crosshair className="w-3.5 h-3.5 text-cyan-600" />
                2D FFT Spectrum
              </span>
              <span className="text-[11px] font-mono text-slate-500">log(1 + |F(u,v)|)</span>
            </div>
            <div className="aspect-square w-full bg-slate-950 rounded border border-slate-200 overflow-hidden relative">
              <canvas
                ref={spectrumCanvasRef}
                width={GRID_SIZE}
                height={GRID_SIZE}
                onMouseMove={handleSpectrumHover}
                onMouseLeave={() => setProbe(null)}
                className="w-full h-full object-contain block cursor-crosshair"
              />
              {probe && (
                <div className="absolute bottom-2 left-2 right-2 bg-slate-950/85 text-slate-100 px-2.5 py-1.5 rounded text-[11px] font-mono tabular-nums flex items-center justify-between pointer-events-none">
                  <span>
                    (u:{probe.u}, v:{probe.v}) · D:{probe.radius.toFixed(1)}
                  </span>
                  <span>H:{(probe.gain * 100).toFixed(0)}%</span>
                </div>
              )}
            </div>
            <p className="text-[11px] text-slate-500">
              DC (0,0) centered. Horizontal fins map to vertical-axis harmonics.
            </p>
          </div>

          {/* IFFT Reconstructed Output */}
          <div className="bg-white border border-slate-200 rounded-lg p-3.5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-800 inline-flex items-center gap-1.5">
                {outputView === 'reconstructed' ? (
                  <Eye className="w-3.5 h-3.5 text-blue-600" />
                ) : (
                  <Layers className="w-3.5 h-3.5 text-amber-600" />
                )}
                {outputView === 'reconstructed' ? 'IFFT Reconstructed' : 'Removed Energy |Δ|'}
              </span>
              <div className="inline-flex p-0.5 bg-slate-100 rounded text-[11px]">
                <button
                  type="button"
                  onClick={() => setOutputView('reconstructed')}
                  className={`px-2 py-0.5 rounded font-medium cursor-pointer whitespace-nowrap ${
                    outputView === 'reconstructed' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  Output
                </button>
                <button
                  type="button"
                  onClick={() => setOutputView('difference')}
                  className={`px-2 py-0.5 rounded font-medium cursor-pointer whitespace-nowrap ${
                    outputView === 'difference' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                  }`}
                >
                  2× Residual
                </button>
              </div>
            </div>
            <div className="aspect-square w-full bg-slate-100 rounded border border-slate-200 overflow-hidden relative">
              <canvas
                ref={outputCanvasRef}
                width={GRID_SIZE}
                height={GRID_SIZE}
                className="w-full h-full object-contain block"
              />
            </div>
            <p className="text-[11px] text-slate-500">
              {outputView === 'reconstructed'
                ? 'Processed spatial copy synthesized via 2D inverse FFT.'
                : 'Amplified spatial difference 2·|Original − Reconstructed|.'}
            </p>
          </div>
        </div>

        {/* Physical Interpretation Note */}
        <div className="bg-white border border-slate-200 rounded-lg px-4 py-3 text-xs text-slate-700 leading-relaxed">
          <span className="font-semibold text-slate-900">Physical Observation: </span>
          {physicalExplanation}
        </div>
      </div>
    </div>
  );
};
