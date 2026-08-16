import React from 'react';
import { CheckCircle2, AlertCircle, Award, ArrowUpRight, TrendingUp, Info } from 'lucide-react';

export default function FeedbackPanel({
  score,
  isCorrect,
  detectedPose,
  targetPose,
  mistakeType,
  faults,
  jointStatuses,
  rules,
  poseProbas
}) {
  const getScoreColor = (s) => {
    if (s >= 85) return 'text-emerald-400 border-emerald-500/40 bg-emerald-500/10';
    if (s >= 65) return 'text-amber-400 border-amber-500/40 bg-amber-500/10';
    return 'text-rose-400 border-rose-500/40 bg-rose-500/10';
  };

  const activeRule = rules?.[targetPose]?.angles || {};

  return (
    <div className="w-full flex flex-col gap-4">
      {/* 1. Primary Status & Score Header Card */}
      <div
        className={`glass-panel p-5 border transition-all ${
          isCorrect
            ? 'border-emerald-500/50 shadow-lg shadow-emerald-500/15'
            : 'border-rose-500/40 shadow-lg shadow-rose-500/10'
        }`}
      >
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-3.5">
            <div
              className={`w-12 h-12 rounded-2xl flex items-center justify-center text-2xl ${
                isCorrect
                  ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/40'
                  : 'bg-rose-500/20 text-rose-400 border border-rose-500/40'
              }`}
            >
              {isCorrect ? <CheckCircle2 className="w-7 h-7" /> : <AlertCircle className="w-7 h-7" />}
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Posture Assessment
                </span>
                <span
                  className={`text-[10px] uppercase font-extrabold px-2 py-0.5 rounded-full border ${
                    isCorrect
                      ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/30'
                      : 'bg-rose-500/20 text-rose-300 border-rose-500/30'
                  }`}
                >
                  {isCorrect ? 'Correct Alignment' : 'Needs Correction'}
                </span>
              </div>
              <h3 className="text-lg font-black text-white mt-0.5">
                {isCorrect ? '✨ Excellent Form!' : `${mistakeType && mistakeType !== 'None' ? `${mistakeType} Adjustment` : 'Alignment Adjustment'}`}
              </h3>
            </div>
          </div>

          {/* Alignment Score Ring */}
          <div className="flex flex-col items-center justify-center">
            <div
              className={`w-14 h-14 rounded-2xl border-2 flex flex-col items-center justify-center font-black ${getScoreColor(
                score
              )}`}
            >
              <span className="text-lg leading-none font-mono">{score}</span>
              <span className="text-[9px] uppercase font-bold tracking-tighter opacity-80">%</span>
            </div>
            <span className="text-[10px] text-slate-400 mt-1 font-medium">Form Score</span>
          </div>
        </div>

        {/* Detected vs Target pose info */}
        <div className="mt-4 pt-3.5 border-t border-slate-800/80 flex items-center justify-between text-xs text-slate-300">
          <div>
            <span className="text-slate-500">Target Asana: </span>
            <strong className="text-sky-300 font-semibold">{targetPose}</strong>
          </div>
          <div>
            <span className="text-slate-500">AI Detected: </span>
            <strong className="text-emerald-300 font-semibold">{detectedPose || 'Detecting...'}</strong>
          </div>
        </div>
      </div>

      {/* 2. Actionable Posture Corrections List */}
      <div className="glass-panel p-5">
        <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3 flex items-center gap-2">
          <TrendingUp className="w-4 h-4 text-sky-400" />
          Real-Time Alignment Guidance
        </h4>

        {faults && faults.length > 0 ? (
          <div className="flex flex-col gap-2.5">
            {faults.map((fault, idx) => (
              <div
                key={idx}
                className="p-3 rounded-xl bg-slate-900/70 border border-rose-500/30 flex items-start justify-between gap-3 text-xs hover:border-rose-500/50 transition-all"
              >
                <div className="flex items-start gap-2.5">
                  <div className="w-2 h-2 rounded-full bg-rose-400 mt-1.5 shrink-0" />
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-bold text-white">{fault.joint}</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 font-mono">
                        {fault.current}° (Target: {fault.target})
                      </span>
                    </div>
                    <p className="text-slate-300 mt-1 text-[11px] font-medium">{fault.suggestion}</p>
                  </div>
                </div>
                <ArrowUpRight className="w-4 h-4 text-slate-500 shrink-0" />
              </div>
            ))}
          </div>
        ) : (
          <div className="p-4 rounded-xl bg-emerald-950/20 border border-emerald-500/30 text-center text-xs text-emerald-300 flex flex-col items-center justify-center gap-1.5">
            <Award className="w-6 h-6 text-emerald-400" />
            <span className="font-bold text-sm text-emerald-200">All Joint Angles within Optimal Range</span>
            <p className="text-slate-400 text-[11px]">Hold this steady position and breathe deeply.</p>
          </div>
        )}
      </div>

      {/* 3. Joint Angle Inspector Breakdown */}
      <div className="glass-panel p-5">
        <h4 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3 flex items-center gap-2">
          <Info className="w-4 h-4 text-indigo-400" />
          Joint Angle Telemetry ({targetPose})
        </h4>

        <div className="grid grid-cols-2 gap-2 text-xs">
          {Object.entries(jointStatuses || {}).map(([key, stat]) => {
            const rule = activeRule[key];
            if (!rule) return null;

            const isFaulty = stat.status === 'faulty';
            const isBorderline = stat.status === 'borderline';

            return (
              <div
                key={key}
                className={`p-2.5 rounded-xl border flex items-center justify-between ${
                  isFaulty
                    ? 'bg-rose-950/20 border-rose-500/30 text-rose-300'
                    : isBorderline
                    ? 'bg-amber-950/20 border-amber-500/30 text-amber-300'
                    : 'bg-slate-900/40 border-slate-800 text-slate-300'
                }`}
              >
                <div>
                  <div className="text-[11px] font-semibold text-slate-200 truncate capitalize">
                    {key.replace(/_/g, ' ').replace('angle', '')}
                  </div>
                  <div className="text-[10px] text-slate-500">
                    Opt: {rule.target_min}°–{rule.target_max}°
                  </div>
                </div>
                <div className="text-right">
                  <span className="font-mono font-bold text-sm">{stat.current}°</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
