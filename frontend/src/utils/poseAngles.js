/**
 * Mathematical Parity Engine for Yoga Posture Angles & Feature Extraction
 * Matches Python src/features.py exactly.
 */

export const KP = {
  nose: 0,
  left_eye: 1,
  right_eye: 2,
  left_ear: 3,
  right_ear: 4,
  left_shoulder: 5,
  right_shoulder: 6,
  left_elbow: 7,
  right_elbow: 8,
  left_wrist: 9,
  right_wrist: 10,
  left_hip: 11,
  right_hip: 12,
  left_knee: 13,
  right_knee: 14,
  left_ankle: 15,
  right_ankle: 16,
};

export const SKELETON_BONES = [
  [0, 1], [0, 2], [1, 3], [2, 4],            // Head
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],   // Arms
  [5, 11], [6, 12], [11, 12],                // Torso
  [11, 13], [13, 15], [12, 14], [14, 16]     // Legs
];

export const LIMB_GROUPS = {
  left_arm: [[5, 7], [7, 9]],
  right_arm: [[6, 8], [8, 10]],
  left_leg: [[11, 13], [13, 15]],
  right_leg: [[12, 14], [14, 16]],
  torso: [[5, 6], [5, 11], [6, 12], [11, 12]],
  head: [[0, 1], [0, 2], [1, 3], [2, 4]]
};

export const ANGLE_NAMES = [
  'left_elbow_angle',
  'right_elbow_angle',
  'left_shoulder_angle',
  'right_shoulder_angle',
  'left_hip_angle',
  'right_hip_angle',
  'left_knee_angle',
  'right_knee_angle',
  'neck_angle',
  'spine_tilt',
  'elbow_asymmetry',
  'shoulder_asymmetry',
  'hip_asymmetry',
  'knee_asymmetry'
];

/**
 * Calculates 3-point angle in degrees [0, 180] formed at vertex p2.
 */
export function calculateAngle(p1, p2, p3) {
  if (!p1 || !p2 || !p3) return 0;
  const v1x = p1[0] - p2[0];
  const v1y = p1[1] - p2[1];
  const v2x = p3[0] - p2[0];
  const v2y = p3[1] - p2[1];

  const norm1 = Math.sqrt(v1x * v1x + v1y * v1y);
  const norm2 = Math.sqrt(v2x * v2x + v2y * v2y);

  if (norm1 < 1e-6 || norm2 < 1e-6) return 0;

  let cosAngle = (v1x * v2x + v1y * v2y) / (norm1 * norm2);
  cosAngle = Math.max(-1.0, Math.min(1.0, cosAngle));
  return (Math.acos(cosAngle) * 180) / Math.PI;
}

/**
 * Calculates the absolute spine tilt angle against the vertical axis [0, 90].
 */
export function calculateSpineTilt(midShoulder, midHip) {
  const vx = Math.abs(midHip[0] - midShoulder[0]);
  const vy = Math.abs(midHip[1] - midShoulder[1]);
  if (vx === 0 && vy === 0) return 0;
  return (Math.atan2(vx, vy) * 180) / Math.PI;
}

/**
 * Extracts 48-dimensional feature dictionary and vector from 17 COCO keypoints.
 * kpts: Array of 17 [x, y, conf]
 */
export function extractPoseFeatures(kpts) {
  if (!kpts || kpts.length !== 17) {
    return { features: {}, vector: new Float32Array(48), valid: false };
  }

  const confs = kpts.map(k => k[2] || 0);
  const meanConf = confs.reduce((a, b) => a + b, 0) / 17;
  const minConf = Math.min(...confs);

  const nose = kpts[0];
  const l_sh = kpts[5];
  const r_sh = kpts[6];
  const l_el = kpts[7];
  const r_el = kpts[8];
  const l_wr = kpts[9];
  const r_wr = kpts[10];
  const l_hp = kpts[11];
  const r_hp = kpts[12];
  const l_kn = kpts[13];
  const r_kn = kpts[14];
  const l_an = kpts[15];
  const r_an = kpts[16];

  const mid_sh = [(l_sh[0] + r_sh[0]) / 2, (l_sh[1] + r_sh[1]) / 2];
  const mid_hp = [(l_hp[0] + r_hp[0]) / 2, (l_hp[1] + r_hp[1]) / 2];

  // 1. Joint angles
  const l_elbow_ang = calculateAngle(l_sh, l_el, l_wr);
  const r_elbow_ang = calculateAngle(r_sh, r_el, r_wr);
  const l_shoulder_ang = calculateAngle(l_el, l_sh, l_hp);
  const r_shoulder_ang = calculateAngle(r_el, r_sh, r_hp);
  const l_hip_ang = calculateAngle(l_sh, l_hp, l_kn);
  const r_hip_ang = calculateAngle(r_sh, r_hp, r_kn);
  const l_knee_ang = calculateAngle(l_hp, l_kn, l_an);
  const r_knee_ang = calculateAngle(r_hp, r_kn, r_an);
  const neck_ang = calculateAngle(nose, mid_sh, mid_hp);
  const spine_tilt = calculateSpineTilt(mid_sh, mid_hp);

  // 2. Asymmetries
  const elbow_asym = Math.abs(l_elbow_ang - r_elbow_ang);
  const shoulder_asym = Math.abs(l_shoulder_ang - r_shoulder_ang);
  const hip_asym = Math.abs(l_hip_ang - r_hip_ang);
  const knee_asym = Math.abs(l_knee_ang - r_knee_ang);

  // 3. Torso-normalized coordinates
  const torso_len = Math.sqrt(
    Math.pow(mid_sh[0] - mid_hp[0], 2) + Math.pow(mid_sh[1] - mid_hp[1], 2)
  );
  const scale = torso_len > 1e-4 ? torso_len : 100.0;

  const features = {
    mean_confidence: meanConf,
    min_confidence: minConf,
    left_elbow_angle: l_elbow_ang,
    right_elbow_angle: r_elbow_ang,
    left_shoulder_angle: l_shoulder_ang,
    right_shoulder_angle: r_shoulder_ang,
    left_hip_angle: l_hip_ang,
    right_hip_angle: r_hip_ang,
    left_knee_angle: l_knee_ang,
    right_knee_angle: r_knee_ang,
    neck_angle: neck_ang,
    spine_tilt: spine_tilt,
    elbow_asymmetry: elbow_asym,
    shoulder_asymmetry: shoulder_asym,
    hip_asymmetry: hip_asym,
    knee_asymmetry: knee_asym,
  };

  const featureNames = [
    'left_elbow_angle', 'right_elbow_angle',
    'left_shoulder_angle', 'right_shoulder_angle',
    'left_hip_angle', 'right_hip_angle',
    'left_knee_angle', 'right_knee_angle',
    'neck_angle', 'spine_tilt',
    'elbow_asymmetry', 'shoulder_asymmetry', 'hip_asymmetry', 'knee_asymmetry'
  ];

  const kpNames = Object.keys(KP);
  for (let i = 0; i < kpNames.length; i++) {
    const name = kpNames[i];
    const nx = (kpts[i][0] - mid_hp[0]) / scale;
    const ny = (kpts[i][1] - mid_hp[1]) / scale;
    features[`norm_${name}_x`] = nx;
    features[`norm_${name}_y`] = ny;
    featureNames.push(`norm_${name}_x`);
    featureNames.push(`norm_${name}_y`);
  }

  const vector = new Float32Array(featureNames.length);
  for (let i = 0; i < featureNames.length; i++) {
    vector[i] = features[featureNames[i]] || 0;
  }

  return { features, vector, featureNames, valid: true, meanConf, minConf };
}

/**
 * Checks angle deviations against reference statistical distributions in pose_rules.json.
 */
export function evaluatePoseDeviations(poseName, features, rules) {
  if (!rules || !rules[poseName] || !features) {
    return { score: 100, faults: [], jointStatuses: {} };
  }

  const poseRule = rules[poseName].angles;
  const faults = [];
  const jointStatuses = {};
  let totalScorePenalty = 0;

  const jointLabelMap = {
    left_elbow_angle: { name: 'Left Elbow', limb: 'left_arm', jointIdx: 7 },
    right_elbow_angle: { name: 'Right Elbow', limb: 'right_arm', jointIdx: 8 },
    left_shoulder_angle: { name: 'Left Shoulder', limb: 'left_arm', jointIdx: 5 },
    right_shoulder_angle: { name: 'Right Shoulder', limb: 'right_arm', jointIdx: 6 },
    left_hip_angle: { name: 'Left Hip', limb: 'left_leg', jointIdx: 11 },
    right_hip_angle: { name: 'Right Hip', limb: 'right_leg', jointIdx: 12 },
    left_knee_angle: { name: 'Left Knee', limb: 'left_leg', jointIdx: 13 },
    right_knee_angle: { name: 'Right Knee', limb: 'right_leg', jointIdx: 14 },
    neck_angle: { name: 'Neck Alignment', limb: 'head', jointIdx: 0 },
    spine_tilt: { name: 'Spine Tilt', limb: 'torso', jointIdx: 5 },
  };

  for (const [key, meta] of Object.entries(jointLabelMap)) {
    const currentVal = features[key];
    const rule = poseRule[key];
    if (!rule || currentVal === undefined) continue;

    const { target_min, target_max, mean } = rule;
    let status = 'correct'; // 'correct' | 'borderline' | 'faulty'
    let message = '';

    if (currentVal < target_min) {
      const diff = Math.round(target_min - currentVal);
      status = diff > 15 ? 'faulty' : 'borderline';
      message = `${meta.name} is too bent (${Math.round(currentVal)}° vs min target ${Math.round(target_min)}°)`;
      totalScorePenalty += status === 'faulty' ? 15 : 6;
      faults.push({
        joint: meta.name,
        key,
        limb: meta.limb,
        current: Math.round(currentVal),
        target: `${Math.round(target_min)}°–${Math.round(target_max)}°`,
        diff,
        type: 'under',
        severity: status,
        suggestion: `Open / extend ${meta.name.toLowerCase()} by ~${diff}°`
      });
    } else if (currentVal > target_max) {
      const diff = Math.round(currentVal - target_max);
      status = diff > 15 ? 'faulty' : 'borderline';
      message = `${meta.name} is overextended (${Math.round(currentVal)}° vs max target ${Math.round(target_max)}°)`;
      totalScorePenalty += status === 'faulty' ? 15 : 6;
      faults.push({
        joint: meta.name,
        key,
        limb: meta.limb,
        current: Math.round(currentVal),
        target: `${Math.round(target_min)}°–${Math.round(target_max)}°`,
        diff,
        type: 'over',
        severity: status,
        suggestion: `Bend / align ${meta.name.toLowerCase()} by ~${diff}°`
      });
    }

    jointStatuses[key] = {
      status,
      current: Math.round(currentVal),
      mean: Math.round(mean),
      targetMin: target_min,
      targetMax: target_max,
      message,
      limb: meta.limb
    };
  }

  const score = Math.max(0, Math.min(100, Math.round(100 - totalScorePenalty)));
  return { score, faults, jointStatuses };
}
