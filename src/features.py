"""
Feature Engineering Module for Yoga Pose Detection & Correction
Calculates 3-point joint angles, spine tilt, body asymmetries, and torso-normalized coordinates.
Designed for 1:1 parity with JavaScript implementation in frontend/src/utils/poseAngles.js.
"""

import numpy as np
from typing import Dict, List, Tuple, Union

# COCO Keypoint Index Mapping
# 0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear
# 5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow
# 9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip
# 13: left_knee, 14: right_knee, 15: left_ankle, 16: right_ankle

KP = {
    "nose": 0, "left_eye": 1, "right_eye": 2, "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6, "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10, "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14, "left_ankle": 15, "right_ankle": 16
}

ANGLE_NAMES = [
    "left_elbow_angle", "right_elbow_angle",
    "left_shoulder_angle", "right_shoulder_angle",
    "left_hip_angle", "right_hip_angle",
    "left_knee_angle", "right_knee_angle",
    "neck_angle", "spine_tilt",
    "elbow_asymmetry", "shoulder_asymmetry", "hip_asymmetry", "knee_asymmetry"
]

def calculate_angle(p1: Union[np.ndarray, List[float]],
                    p2: Union[np.ndarray, List[float]],
                    p3: Union[np.ndarray, List[float]]) -> float:
    """
    Computes angle at vertex p2 formed by lines (p1 -> p2) and (p3 -> p2) in degrees [0, 180].
    """
    p1 = np.array(p1[:2], dtype=np.float32)
    p2 = np.array(p2[:2], dtype=np.float32)
    p3 = np.array(p3[:2], dtype=np.float32)
    
    v1 = p1 - p2
    v2 = p3 - p2
    
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    
    if norm1 < 1e-6 or norm2 < 1e-6:
        return 0.0
        
    cos_angle = np.dot(v1, v2) / (norm1 * norm2)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle_rad = np.arccos(cos_angle)
    return float(np.degrees(angle_rad))

def calculate_spine_tilt(mid_shoulder: np.ndarray, mid_hip: np.ndarray) -> float:
    """
    Calculates the absolute tilt angle of the spine vector (mid_shoulder -> mid_hip)
    relative to the vertical axis in degrees [0, 90].
    """
    v = mid_hip - mid_shoulder # Vector pointing down the torso
    vx, vy = abs(v[0]), abs(v[1])
    if vx == 0 and vy == 0:
        return 0.0
    tilt_rad = np.arctan2(vx, vy)
    return float(np.degrees(tilt_rad))

def extract_pose_features(kpts: Union[np.ndarray, List[List[float]]]) -> Dict[str, float]:
    """
    Extracts complete dictionary of angle, asymmetry, and normalized coordinate features
    from 17 COCO keypoints (shape: 17x3 or 17x2).
    """
    k = np.array(kpts, dtype=np.float32)
    if k.shape[0] != 17:
        raise ValueError(f"Expected 17 keypoints, got {k.shape[0]}")
        
    confs = k[:, 2] if k.shape[1] > 2 else np.ones(17)
    mean_conf = float(np.mean(confs))
    min_conf = float(np.min(confs))
    
    # Extract key anatomical points
    nose = k[0, :2]
    l_sh, r_sh = k[5, :2], k[6, :2]
    l_el, r_el = k[7, :2], k[8, :2]
    l_wr, r_wr = k[9, :2], k[10, :2]
    l_hp, r_hp = k[11, :2], k[12, :2]
    l_kn, r_kn = k[13, :2], k[14, :2]
    l_an, r_an = k[15, :2], k[16, :2]
    
    mid_sh = (l_sh + r_sh) / 2.0
    mid_hp = (l_hp + r_hp) / 2.0
    
    # 1. Primary Joint Angles (Degrees)
    l_elbow_ang = calculate_angle(l_sh, l_el, l_wr)
    r_elbow_ang = calculate_angle(r_sh, r_el, r_wr)
    
    l_shoulder_ang = calculate_angle(l_el, l_sh, l_hp)
    r_shoulder_ang = calculate_angle(r_el, r_sh, r_hp)
    
    l_hip_ang = calculate_angle(l_sh, l_hp, l_kn)
    r_hip_ang = calculate_angle(r_sh, r_hp, r_kn)
    
    l_knee_ang = calculate_angle(l_hp, l_kn, l_an)
    r_knee_ang = calculate_angle(r_hp, r_kn, r_an)
    
    neck_ang = calculate_angle(nose, mid_sh, mid_hp)
    spine_tilt = calculate_spine_tilt(mid_sh, mid_hp)
    
    # 2. Left / Right Asymmetries (Absolute Differences)
    elbow_asym = abs(l_elbow_ang - r_elbow_ang)
    shoulder_asym = abs(l_shoulder_ang - r_shoulder_ang)
    hip_asym = abs(l_hip_ang - r_hip_ang)
    knee_asym = abs(l_knee_ang - r_knee_ang)
    
    # 3. Position-Invariant Torso-Normalized Keypoint Coordinates
    torso_len = np.linalg.norm(mid_sh - mid_hp)
    scale = torso_len if torso_len > 1e-4 else 100.0
    norm_kpts = (k[:, :2] - mid_hp) / scale
    
    features = {
        # Confidence Metrics
        "mean_confidence": mean_conf,
        "min_confidence": min_conf,
        
        # Primary Angles
        "left_elbow_angle": l_elbow_ang,
        "right_elbow_angle": r_elbow_ang,
        "left_shoulder_angle": l_shoulder_ang,
        "right_shoulder_angle": r_shoulder_ang,
        "left_hip_angle": l_hip_ang,
        "right_hip_angle": r_hip_ang,
        "left_knee_angle": l_knee_ang,
        "right_knee_angle": r_knee_ang,
        "neck_angle": neck_ang,
        "spine_tilt": spine_tilt,
        
        # Asymmetries
        "elbow_asymmetry": elbow_asym,
        "shoulder_asymmetry": shoulder_asym,
        "hip_asymmetry": hip_asym,
        "knee_asymmetry": knee_asym,
    }
    
    # Flatten 17 normalized coords: norm_nose_x, norm_nose_y, etc.
    for i, name in enumerate(KP.keys()):
        features[f"norm_{name}_x"] = float(norm_kpts[i, 0])
        features[f"norm_{name}_y"] = float(norm_kpts[i, 1])
        
    return features

def get_feature_names() -> List[str]:
    """
    Returns ordered list of all feature names for ML models.
    """
    # Base angles + asymmetries
    base_names = [
        "left_elbow_angle", "right_elbow_angle",
        "left_shoulder_angle", "right_shoulder_angle",
        "left_hip_angle", "right_hip_angle",
        "left_knee_angle", "right_knee_angle",
        "neck_angle", "spine_tilt",
        "elbow_asymmetry", "shoulder_asymmetry",
        "hip_asymmetry", "knee_asymmetry"
    ]
    # Normalized coords
    coord_names = []
    for name in KP.keys():
        coord_names.append(f"norm_{name}_x")
        coord_names.append(f"norm_{name}_y")
    return base_names + coord_names

def extract_feature_vector(kpts: Union[np.ndarray, List[List[float]]]) -> np.ndarray:
    """
    Returns 1D numpy array of ordered features.
    """
    feat_dict = extract_pose_features(kpts)
    feat_names = get_feature_names()
    return np.array([feat_dict[fn] for fn in feat_names], dtype=np.float32)
