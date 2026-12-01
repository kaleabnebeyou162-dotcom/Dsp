import { useState } from 'react';
import { RotateCcw } from 'lucide-react';
import { ImageFftLab } from './components/ImageFftLab';
import { AudioFftLab } from './components/AudioFftLab';
import { VideoFftLab } from './components/VideoFftLab';
import { DftVsFftLab } from './components/DftVsFftLab';

type LabTab = 'image' | 'audio' | 'video' | 'dft-vs-fft';

export default function App() {
  const [activeTab, setActiveTab] = useState<LabTab>('image');
  const [resetCounter, setResetCounter] = useState(0);

  const handleGlobalReset = () => {
    setResetCounter((c) => c + 1);
  };

  const navigateToTab = (tab: LabTab) => {
    setActiveTab(tab);
    const stage = document.getElementById('workbench-stage');
    stage?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Three-Zone Top Bar */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30">
        <div className="max-w-[1440px] mx-auto px-6 h-14 flex items-center justify-between gap-8">
          <a
            href="#top"
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            Fourier Workbench
          </a>

          <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
            <button
              type="button"
              onClick={() => navigateToTab('image')}
              className={`hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'image' ? 'text-slate-900 underline underline-offset-4 decoration-blue-600 decoration-2' : ''
              }`}
            >
              Image 2D FFT
            </button>
            <button
              type="button"
              onClick={() => navigateToTab('audio')}
              className={`hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'audio' ? 'text-slate-900 underline underline-offset-4 decoration-blue-600 decoration-2' : ''
              }`}
            >
              Audio 1D FFT
            </button>
            <button
              type="button"
              onClick={() => navigateToTab('video')}
              className={`hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'video' ? 'text-slate-900 underline underline-offset-4 decoration-blue-600 decoration-2' : ''
              }`}
            >
              Video Frame FFT
            </button>
            <button
              type="button"
              onClick={() => navigateToTab('dft-vs-fft')}
              className={`hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'dft-vs-fft' ? 'text-slate-900 underline underline-offset-4 decoration-blue-600 decoration-2' : ''
              }`}
            >
              DFT vs. FFT
            </button>
            <a
              href="#transform-theory"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Theory
            </a>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleGlobalReset}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset Media
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main id="top" className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-6 space-y-8">
        {/* Workspace Intro & Module Switcher */}
        <section id="workbench-stage" className="space-y-4">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-slate-200 pb-4">
            <div className="space-y-1">
              <h1 className="text-2xl font-semibold tracking-tight text-slate-900 text-balance">
                Interactive Frequency-Domain Laboratory
              </h1>
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                <span>Local Cooley-Tukey Radix-2 FFT</span>
                <span aria-hidden="true">·</span>
                <span>Fixed Built-In Assets</span>
                <span aria-hidden="true">·</span>
                <span>Non-Destructive IFFT Reconstruction</span>
              </div>
            </div>

            <div
              role="tablist"
              aria-label="FFT Media Laboratory Mode"
              className="inline-flex items-center gap-1 p-1 bg-slate-200/75 rounded-lg self-start md:self-auto"
            >
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'image'}
                onClick={() => setActiveTab('image')}
                className={`px-3.5 py-1.5 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  activeTab === 'image'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                01. Image 2D FFT
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'audio'}
                onClick={() => setActiveTab('audio')}
                className={`px-3.5 py-1.5 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  activeTab === 'audio'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                02. Audio 1D FFT
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'video'}
                onClick={() => setActiveTab('video')}
                className={`px-3.5 py-1.5 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  activeTab === 'video'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                03. Video Frame FFT
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'dft-vs-fft'}
                onClick={() => setActiveTab('dft-vs-fft')}
                className={`px-3.5 py-1.5 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  activeTab === 'dft-vs-fft'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                04. DFT vs. FFT
              </button>
            </div>
          </div>

          {/* Active Interactive Laboratory */}
          {activeTab === 'image' && <ImageFftLab resetSignal={resetCounter} />}
          {activeTab === 'audio' && <AudioFftLab resetSignal={resetCounter} />}
          {activeTab === 'video' && <VideoFftLab resetSignal={resetCounter} />}
          {activeTab === 'dft-vs-fft' && <DftVsFftLab />}
        </section>

        {/* Mathematical Reference */}
        <section id="transform-theory" className="pt-6 border-t border-slate-200 space-y-4">
          <div className="space-y-1">
            <h2 className="text-lg font-semibold text-slate-900">
              Mathematical Foundations
            </h2>
            <p className="text-xs text-slate-600 max-w-2xl">
              Every visual and acoustic transformation above computes exact forward and inverse complex transforms directly in browser memory without modifying the fixed source files.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-2.5">
              <h3 className="text-sm font-semibold text-slate-900">
                1D Discrete Fourier Transform
              </h3>
              <p className="font-mono text-xs bg-slate-50 border border-slate-200 rounded px-3 py-2 text-slate-800">
                X[k] = Σ x[n] · e^(−i·2π·k·n / N)
              </p>
              <p className="text-xs text-slate-600 leading-relaxed">
                Decomposes the 22.05 kHz speech recording into N = 524,288 complex bins spaced by Δf = 0.042 Hz. Parabolic interpolation pinpoints vocal pitch and formant peaks before zero-phase masking and 1/N inverse synthesis.
              </p>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-2.5">
              <h3 className="text-sm font-semibold text-slate-900">
                2D Separable Spatial FFT
              </h3>
              <p className="font-mono text-xs bg-slate-50 border border-slate-200 rounded px-3 py-2 text-slate-800">
                F(u,v) = Σₓ Σᵧ I(x,y) · e^(−i·2π(ux/W + vy/H))
              </p>
              <p className="text-xs text-slate-600 leading-relaxed">
                Computed via row-wise then column-wise 1D FFTs across R, G, and B channels. Quadrant shifting centers the DC average at (W/2, H/2), placing smooth gradients near the center and sharp edges toward the perimeter.
              </p>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-2.5">
              <h3 className="text-sm font-semibold text-slate-900">
                Spectral Masking &amp; Roll-Off
              </h3>
              <p className="font-mono text-xs bg-slate-50 border border-slate-200 rounded px-3 py-2 text-slate-800">
                G(u,v) = H(u,v) · F(u,v) → IFFT(G)
              </p>
              <p className="text-xs text-slate-600 leading-relaxed">
                Pointwise multiplication in frequency space is equivalent to spatial convolution. Hard brick-wall (Ideal) cutoffs induce concentric Gibbs ringing, whereas Gaussian and Butterworth masks provide smooth spatial transitions.
              </p>
            </div>
          </div>
        </section>
      </main>

      {/* Clean Footer */}
      <footer className="border-t border-slate-200 bg-white mt-8">
        <div className="max-w-[1440px] mx-auto px-6 py-4 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-slate-500">
          <span>Fourier Workbench · Browser-Local FFT &amp; IFFT Demonstration</span>
          <span className="font-mono">Assets: /assets/sample-image.jpg · sample-audio.wav · sample-video.mp4</span>
        </div>
      </footer>
    </div>
  );
}
