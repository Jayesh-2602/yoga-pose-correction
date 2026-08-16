import React, { useRef, useEffect } from 'react';
import { SKELETON_BONES, LIMB_GROUPS } from '../utils/poseAngles';

export default function SkeletonCanvas({
  width,
  height,
  keypoints,
  confidence,
  jointStatuses,
  isCorrect,
  detected
}) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, width, height);

    if (!detected || !keypoints || keypoints.length < 17) {
      return;
    }

    const CONF_THRESH = 0.25;

    // Helper to get color for a bone based on faulty joint evaluations
    const getBoneColor = (p1Idx, p2Idx) => {
      // Check if this bone belongs to any faulty limb
      let isLimbFaulty = false;
      let isLimbBorderline = false;

      // Arm check
      if ([5, 7, 9].includes(p1Idx) && [5, 7, 9].includes(p2Idx)) {
        if (jointStatuses?.left_elbow_angle?.status === 'faulty' || jointStatuses?.left_shoulder_angle?.status === 'faulty') isLimbFaulty = true;
        if (jointStatuses?.left_elbow_angle?.status === 'borderline' || jointStatuses?.left_shoulder_angle?.status === 'borderline') isLimbBorderline = true;
      }
      if ([6, 8, 10].includes(p1Idx) && [6, 8, 10].includes(p2Idx)) {
        if (jointStatuses?.right_elbow_angle?.status === 'faulty' || jointStatuses?.right_shoulder_angle?.status === 'faulty') isLimbFaulty = true;
        if (jointStatuses?.right_elbow_angle?.status === 'borderline' || jointStatuses?.right_shoulder_angle?.status === 'borderline') isLimbBorderline = true;
      }
      // Leg check
      if ([11, 13, 15].includes(p1Idx) && [11, 13, 15].includes(p2Idx)) {
        if (jointStatuses?.left_knee_angle?.status === 'faulty' || jointStatuses?.left_hip_angle?.status === 'faulty') isLimbFaulty = true;
        if (jointStatuses?.left_knee_angle?.status === 'borderline' || jointStatuses?.left_hip_angle?.status === 'borderline') isLimbBorderline = true;
      }
      if ([12, 14, 16].includes(p1Idx) && [12, 14, 16].includes(p2Idx)) {
        if (jointStatuses?.right_knee_angle?.status === 'faulty' || jointStatuses?.right_hip_angle?.status === 'faulty') isLimbFaulty = true;
        if (jointStatuses?.right_knee_angle?.status === 'borderline' || jointStatuses?.right_hip_angle?.status === 'borderline') isLimbBorderline = true;
      }

      if (isLimbFaulty) return '#f43f5e'; // Rose / Red
      if (isLimbBorderline) return '#f59e0b'; // Amber / Orange
      return '#10b981'; // Emerald Green
    };

    // 1. Draw glowing skeleton bones
    SKELETON_BONES.forEach(([p1Idx, p2Idx]) => {
      const p1 = keypoints[p1Idx];
      const p2 = keypoints[p2Idx];

      if (p1 && p2 && p1[2] >= CONF_THRESH && p2[2] >= CONF_THRESH) {
        const boneColor = getBoneColor(p1Idx, p2Idx);

        // Glow pass
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(p1[0], p1[1]);
        ctx.lineTo(p2[0], p2[1]);
        ctx.strokeStyle = boneColor;
        ctx.lineWidth = 8;
        ctx.globalAlpha = 0.35;
        ctx.lineCap = 'round';
        ctx.stroke();
        ctx.restore();

        // Sharp solid pass
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(p1[0], p1[1]);
        ctx.lineTo(p2[0], p2[1]);
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 3.5;
        ctx.lineCap = 'round';
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(p1[0], p1[1]);
        ctx.lineTo(p2[0], p2[1]);
        ctx.strokeStyle = boneColor;
        ctx.lineWidth = 2.5;
        ctx.stroke();
        ctx.restore();
      }
    });

    // 2. Draw keypoint circles
    keypoints.forEach((kp, idx) => {
      if (!kp || kp[2] < CONF_THRESH) return;

      const [x, y] = kp;
      const isCore = [5, 6, 11, 12].includes(idx); // Shoulders & hips

      ctx.save();
      // Outer glow
      ctx.beginPath();
      ctx.arc(x, y, isCore ? 7 : 5, 0, 2 * Math.PI);
      ctx.fillStyle = isCore ? '#38bdf8' : '#6366f1';
      ctx.shadowColor = '#38bdf8';
      ctx.shadowBlur = 10;
      ctx.fill();

      // Inner white center
      ctx.beginPath();
      ctx.arc(x, y, isCore ? 3.5 : 2.5, 0, 2 * Math.PI);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
      ctx.restore();
    });

    // 3. Render Joint Angle Callout Chips (e.g. Left Knee, Right Elbow)
    const angleCallouts = [
      { key: 'left_elbow_angle', kpIdx: 7, label: 'L-Elbow' },
      { key: 'right_elbow_angle', kpIdx: 8, label: 'R-Elbow' },
      { key: 'left_knee_angle', kpIdx: 13, label: 'L-Knee' },
      { key: 'right_knee_angle', kpIdx: 14, label: 'R-Knee' },
      { key: 'spine_tilt', kpIdx: 5, label: 'Spine' },
    ];

    angleCallouts.forEach(({ key, kpIdx, label }) => {
      const jointInfo = jointStatuses?.[key];
      const kp = keypoints[kpIdx];

      if (jointInfo && kp && kp[2] >= CONF_THRESH) {
        const x = kp[0] + 12;
        const y = kp[1] - 8;
        const deg = `${jointInfo.current}°`;
        const text = `${label}: ${deg}`;

        ctx.save();
        ctx.font = 'bold 10px JetBrains Mono, monospace';
        const textMetrics = ctx.measureText(text);
        const padding = 4;
        const bgW = textMetrics.width + padding * 2;
        const bgH = 16;

        // Background chip
        ctx.fillStyle =
          jointInfo.status === 'faulty'
            ? 'rgba(244, 63, 94, 0.9)'
            : jointInfo.status === 'borderline'
            ? 'rgba(245, 158, 11, 0.9)'
            : 'rgba(15, 23, 42, 0.85)';
        ctx.strokeStyle =
          jointInfo.status === 'faulty'
            ? '#f43f5e'
            : jointInfo.status === 'borderline'
            ? '#f59e0b'
            : '#38bdf8';
        ctx.lineWidth = 1;

        ctx.beginPath();
        ctx.roundRect(x, y - 12, bgW, bgH, 4);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#ffffff';
        ctx.fillText(text, x + padding, y);
        ctx.restore();
      }
    });

  }, [width, height, keypoints, confidence, jointStatuses, isCorrect, detected]);

  return (
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      className="absolute inset-0 w-full h-full pointer-events-none z-20"
    />
  );
}
