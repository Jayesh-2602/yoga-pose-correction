import React from 'react';
import { Play, Pause, RotateCcw, FastForward } from 'lucide-react';

export const SAMPLE_VIDEOS = [
  {
    id: 'tadasana_right',
    title: 'Tadasana (Right Alignment)',
    file: '/videos/tadasana_right.mp4',
    pose: 'Tadasana',
    desc: 'Upright elongation with vertical spine and straight arms'
  },
  {
    id: 'tadasana_wrong',
    title: 'Tadasana (Wrong Form)',
    file: '/videos/tadasana_wrong.mp4',
    pose: 'Tadasana',
    desc: 'Bent elbows and asymmetric shoulder elevation'
  },
  {
    id: 'parvatasana_right',
    title: 'Parvatasana (Right Alignment)',
    file: '/videos/parvatasana_right.mp4',
    pose: 'Parvatasana',
    desc: 'Sharp triangular base with extended spine'
  },
  {
    id: 'parvatasana_wrong',
    title: 'Parvatasana (Wrong Form)',
    file: '/videos/parvatasana_wrong.mp4',
    pose: 'Parvatasana',
    desc: 'Sagging hips and bent knees'
  },
  {
    id: 'vajrasana_right',
    title: 'Vajrasana (Right Form)',
    file: '/videos/vajrasana_right.mp4',
    pose: 'Vajrasana',
    desc: 'Kneeling diamond posture on heels'
  }
];

export default function DemoVideoControls({
  selectedVideo,
  onSelectVideo,
  isPlaying,
  onTogglePlay,
  playbackRate,
  onChangePlaybackRate
}) {
  return (
    <div className="w-full glass-panel p-4 mt-4">
      <div className="flex items-center justify-between mb-3">
        <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400">
          Mendeley Academic Dataset Video Clips
        </h4>
        <div className="flex items-center gap-2">
          <button
            onClick={onTogglePlay}
            className="btn-glass text-xs py-1 px-2.5 flex items-center gap-1.5"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            <span>{isPlaying ? 'Pause' : 'Play'}</span>
          </button>
          <button
            onClick={() => onChangePlaybackRate(playbackRate === 1 ? 0.5 : 1)}
            className="btn-glass text-xs py-1 px-2.5"
            title="Toggle Slow Motion"
          >
            {playbackRate}x Speed
          </button>
        </div>
      </div>

      {/* Video Pills */}
      <div className="flex flex-wrap gap-2">
        {SAMPLE_VIDEOS.map((v) => {
          const isSelected = selectedVideo.id === v.id;
          return (
            <button
              key={v.id}
              onClick={() => onSelectVideo(v)}
              className={`px-3 py-2 rounded-xl text-left text-xs border transition-all ${
                isSelected
                  ? 'bg-sky-500/20 border-sky-400 text-sky-200 shadow-md shadow-sky-500/20'
                  : 'bg-slate-900/50 border-slate-800 text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
              }`}
            >
              <div className="font-bold flex items-center gap-1.5">
                <span className={`w-2 h-2 rounded-full ${v.id.includes('right') ? 'bg-emerald-400' : 'bg-rose-400'}`} />
                {v.title}
              </div>
              <div className="text-[10px] text-slate-400 mt-0.5">{v.desc}</div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
