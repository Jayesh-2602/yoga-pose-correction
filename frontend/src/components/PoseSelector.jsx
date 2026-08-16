import React from 'react';
import { Sparkles, Check } from 'lucide-react';

export const YOGA_POSES_METADATA = [
  {
    id: 'Tadasana',
    name: 'Tadasana',
    english: 'Palm Tree / Mountain Stretch',
    category: 'Standing',
    icon: '🧍',
    description: 'Upright spinal lengthening with arms extended vertically overhead.',
    keyAngle: 'Elbows & Spine ~180°'
  },
  {
    id: 'Parvatasana',
    name: 'Parvatasana',
    english: 'Mountain Pose',
    category: 'Seated / Inverted',
    icon: '⛰️',
    description: 'Firm triangular base with straight spine and extended overhead arms.',
    keyAngle: 'Hips ~75°, Knees straight'
  },
  {
    id: 'Bhujangasana',
    name: 'Bhujangasana',
    english: 'Cobra Pose',
    category: 'Prone Reclining',
    icon: '🐍',
    description: 'Gentle backward chest lift with grounded pelvis and open shoulders.',
    keyAngle: 'Spine tilt ~40°, Arms bent'
  },
  {
    id: 'Ardhakati Chakrasana',
    name: 'Ardhakati Chakrasana',
    english: 'Half Wheel Lateral Bend',
    category: 'Standing Lateral',
    icon: '🤸',
    description: 'Standing sideways bend with one arm sweeping upward along ear.',
    keyAngle: 'Lateral torso bend ~30°'
  },
  {
    id: 'Marjariasana',
    name: 'Marjariasana',
    english: 'Cat-Cow Pose',
    category: 'All-Fours',
    icon: '🐈',
    description: 'Table-top spinal flexion and extension with 90° arm/thigh alignment.',
    keyAngle: 'Hips 90°, Shoulders 90°'
  },
  {
    id: 'Sarvangasana',
    name: 'Sarvangasana',
    english: 'Shoulder Stand',
    category: 'Inverted',
    icon: '⬆️',
    description: 'Full vertical inversion supported on shoulders and upper arms.',
    keyAngle: 'Spine 180° Inverted'
  },
  {
    id: 'Viparita Karani',
    name: 'Viparita Karani',
    english: 'Legs-Up-The-Wall',
    category: 'Inverted Restorative',
    icon: '📐',
    description: 'L-shaped restorative inversion with legs raised 90° to torso.',
    keyAngle: 'Hip angle 90°'
  },
  {
    id: 'Anantasana',
    name: 'Anantasana',
    english: 'Sleeping Vishnu Leg Lift',
    category: 'Side Reclining',
    icon: '🧘',
    description: 'Side-lying balance holding big toe with raised vertical leg.',
    keyAngle: 'Hip abduction ~90°'
  },
  {
    id: 'Kati Chakrasana',
    name: 'Kati Chakrasana',
    english: 'Waist Twisting Posture',
    category: 'Standing Twist',
    icon: '🔄',
    description: 'Standing dynamic spinal rotation with wrap-around arms.',
    keyAngle: 'Spinal twist asymmetry'
  },
  {
    id: 'Vajrasana',
    name: 'Vajrasana',
    english: 'Thunderbolt Kneeling',
    category: 'Kneeling',
    icon: '🧎',
    description: 'Kneeling diamond posture on heels with erect upright spine.',
    keyAngle: 'Knees ~35° (bent)'
  }
];

export default function PoseSelector({ selectedPose, onSelectPose, detectedPose, isAutoMode, setIsAutoMode }) {
  return (
    <div className="w-full glass-panel p-5">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h2 className="text-base font-bold text-white flex items-center gap-2">
            Target Asana Selection
          </h2>
          <p className="text-xs text-slate-400">Choose a specific yoga posture to practice or enable AI Auto-Detect</p>
        </div>

        {/* Auto-Detect Toggle Button */}
        <button
          onClick={() => setIsAutoMode(!isAutoMode)}
          className={`flex items-center gap-2 px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all ${
            isAutoMode
              ? 'bg-gradient-to-r from-indigo-500 to-sky-500 text-white shadow-lg shadow-indigo-500/25 border border-indigo-400/40'
              : 'bg-slate-800/80 text-slate-300 border border-slate-700 hover:border-slate-600'
          }`}
        >
          <Sparkles className={`w-3.5 h-3.5 ${isAutoMode ? 'text-amber-300 animate-pulse' : 'text-slate-400'}`} />
          <span>{isAutoMode ? '✨ AI Auto-Detect Active' : 'Enable Auto-Detect'}</span>
        </button>
      </div>

      {/* Poses Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-2.5">
        {YOGA_POSES_METADATA.map((pose) => {
          const isSelected = !isAutoMode && selectedPose === pose.id;
          const isDetected = isAutoMode && detectedPose === pose.id;

          return (
            <button
              key={pose.id}
              onClick={() => {
                setIsAutoMode(false);
                onSelectPose(pose.id);
              }}
              className={`text-left p-2.5 rounded-xl border transition-all relative overflow-hidden group ${
                isSelected
                  ? 'bg-gradient-to-b from-sky-500/20 to-indigo-500/10 border-sky-500 shadow-md shadow-sky-500/20'
                  : isDetected
                  ? 'bg-emerald-500/15 border-emerald-500 shadow-md shadow-emerald-500/20'
                  : 'bg-slate-900/50 border-slate-800/80 hover:bg-slate-800/60 hover:border-slate-700'
              }`}
            >
              {isSelected && (
                <div className="absolute top-2 right-2 w-4 h-4 rounded-full bg-sky-500 flex items-center justify-center text-[10px] text-white">
                  <Check className="w-2.5 h-2.5" />
                </div>
              )}
              {isDetected && (
                <span className="absolute top-1.5 right-1.5 text-[9px] font-bold px-1.5 py-0.5 rounded bg-emerald-500/30 text-emerald-300 border border-emerald-500/40">
                  Live
                </span>
              )}

              <div className="text-xl mb-1">{pose.icon}</div>
              <h3 className="text-xs font-bold text-slate-100 truncate">{pose.name}</h3>
              <p className="text-[10px] text-slate-400 truncate">{pose.english}</p>
              <div className="mt-1.5 flex items-center justify-between text-[9px] text-slate-500">
                <span className="truncate">{pose.category}</span>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
