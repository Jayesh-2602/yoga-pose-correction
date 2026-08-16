import React from 'react';
import { ShieldCheck, Video, Upload, Film, Volume2, VolumeX, Cpu, Activity } from 'lucide-react';

export default function Header({
  activeMode,
  setActiveMode,
  audioEnabled,
  setAudioEnabled,
  fps,
  latencyMs,
  confidence,
  isModelReady
}) {
  return (
    <header className="w-full px-6 py-4 glass-panel flex flex-wrap items-center justify-between gap-4 sticky top-4 z-40 mb-6">
      {/* Brand Title */}
      <div className="flex items-center gap-3">
        <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-indigo-500 via-sky-400 to-emerald-400 flex items-center justify-center shadow-lg shadow-sky-500/20 text-2xl">
          🧘
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-xl font-bold tracking-tight bg-clip-text text-transparent bg-gradient-to-r from-sky-400 via-indigo-200 to-emerald-400">
              YogAI Pro
            </h1>
            <span className="text-[10px] uppercase font-bold tracking-wider px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
              v2.0 Client-AI
            </span>
          </div>
          <p className="text-xs text-slate-400">Real-Time YOLO26-Pose Posture Correction</p>
        </div>
      </div>

      {/* Mode Switcher Tabs */}
      <div className="flex items-center bg-slate-900/80 p-1 rounded-xl border border-slate-800">
        <button
          onClick={() => setActiveMode('webcam')}
          className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
            activeMode === 'webcam'
              ? 'bg-sky-500 text-white shadow-md shadow-sky-500/25'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          <Video className="w-3.5 h-3.5" />
          Live Webcam
        </button>

        <button
          onClick={() => setActiveMode('sample')}
          className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
            activeMode === 'sample'
              ? 'bg-sky-500 text-white shadow-md shadow-sky-500/25'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          <Film className="w-3.5 h-3.5" />
          Demo Dataset Videos
        </button>

        <button
          onClick={() => setActiveMode('upload')}
          className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
            activeMode === 'upload'
              ? 'bg-sky-500 text-white shadow-md shadow-sky-500/25'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          <Upload className="w-3.5 h-3.5" />
          Upload Video
        </button>
      </div>

      {/* Right Tools: Privacy Badge & Telemetry */}
      <div className="flex items-center gap-3">
        {/* Telemetry Chips */}
        <div className="hidden lg:flex items-center gap-2 text-xs font-mono text-slate-300">
          <div className="glass-pill text-[11px] text-sky-300">
            <Activity className="w-3 h-3 text-sky-400" />
            <span>{fps} FPS</span>
          </div>
          <div className="glass-pill text-[11px] text-emerald-300">
            <Cpu className="w-3 h-3 text-emerald-400" />
            <span>{latencyMs} ms</span>
          </div>
          <div className="glass-pill text-[11px] text-indigo-300">
            <span>Conf: {Math.round(confidence * 100)}%</span>
          </div>
        </div>

        {/* 100% Client-Side Privacy Badge */}
        <div
          title="All video frames and pose calculations run 100% inside your browser WebAssembly. Zero video or keypoint data is transmitted to the cloud."
          className="glass-pill bg-emerald-950/40 text-emerald-400 border-emerald-500/30 cursor-help"
        >
          <ShieldCheck className="w-4 h-4 text-emerald-400" />
          <span className="text-xs font-semibold">100% On-Device</span>
        </div>

        {/* Audio Coach Toggle */}
        <button
          onClick={() => setAudioEnabled(!audioEnabled)}
          className={`p-2 rounded-xl border transition-all ${
            audioEnabled
              ? 'bg-indigo-600/30 text-indigo-300 border-indigo-500/50 hover:bg-indigo-600/40'
              : 'bg-slate-800 text-slate-400 border-slate-700 hover:text-white'
          }`}
          title={audioEnabled ? 'Audio Coach Active (Click to mute)' : 'Muted (Click to enable voice feedback)'}
        >
          {audioEnabled ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
        </button>
      </div>
    </header>
  );
}
