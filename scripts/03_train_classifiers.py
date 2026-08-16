#!/usr/bin/env python3
"""
Step 4 — Train Three Classifiers & Extract Pose Angle Rulesets
1. Pose Classifier (10-class)
2. Correctness Classifier (Right vs. Wrong, with per-pose evaluation)
3. Mistake-Type Classifier (Multi-class on normalized mistake categories)
4. Reference Angle Distribution & Heuristic Ruleset Generator (pose_rules.json)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.features import extract_pose_features, get_feature_names, ANGLE_NAMES, KP

COCO_KP_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

def load_and_prepare_dataset(keypoints_csv="data/extracted_keypoints.csv"):
    """
    Loads extracted keypoints dataset, computes feature vectors, and filters undetected records.
    """
    df = pd.read_csv(keypoints_csv)
    print(f"Loaded {len(df)} records from {keypoints_csv}")
    
    # Filter only successfully detected images
    df_valid = df[df["detected"] == True].copy().reset_index(drop=True)
    print(f"Valid detected samples: {len(df_valid)} / {len(df)} ({len(df_valid)/len(df)*100:.2f}%)")
    
    # Extract features for all valid samples
    feature_names = get_feature_names()
    print(f"Extracting {len(feature_names)} engineered features per sample...")
    
    feat_rows = []
    for idx, row in df_valid.iterrows():
        # Reconstruct (17, 3) keypoints
        kpts = np.zeros((17, 3), dtype=np.float32)
        for ki, kname in enumerate(COCO_KP_NAMES):
            kpts[ki, 0] = row[f"{kname}_x"]
            kpts[ki, 1] = row[f"{kname}_y"]
            kpts[ki, 2] = row[f"{kname}_conf"]
            
        feats = extract_pose_features(kpts)
        feat_rows.append([feats[fn] for fn in feature_names])
        
    X_feats = np.array(feat_rows, dtype=np.float32)
    return df_valid, X_feats, feature_names

def train_pose_classifier(df, X, feature_names, output_dir="models", reports_dir="reports"):
    """
    Classifier 1: 10-Class Pose Identification Model
    """
    print("\n" + "=" * 70)
    print("TRAINING CLASSIFIER 1: POSE CLASSIFIER (10 CLASSES)")
    print("=" * 70)
    
    le_pose = LabelEncoder()
    y = le_pose.fit_transform(df["pose"])
    pose_classes = list(le_pose.classes_)
    
    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X, y, df, test_size=0.2, random_state=42, stratify=y
    )
    
    clf = RandomForestClassifier(n_estimators=150, max_depth=20, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    
    print(f"\nPose Classifier Accuracy: {acc * 100:.2f}% | Macro F1: {macro_f1 * 100:.2f}%\n")
    report = classification_report(y_test, y_pred, target_names=pose_classes, digits=4)
    print("Classification Report:\n", report)
    
    # Save Report
    with open(f"{reports_dir}/pose_classifier_report.txt", "w") as f:
        f.write(f"Pose Classifier Accuracy: {acc * 100:.2f}%\n\n")
        f.write(report)
        
    # Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=pose_classes, yticklabels=pose_classes)
    plt.title(f"Pose Classifier Confusion Matrix (Acc: {acc*100:.2f}%)")
    plt.xlabel("Predicted Pose")
    plt.ylabel("Ground Truth Pose")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(f"{reports_dir}/pose_confusion_matrix.png", dpi=300)
    plt.close()
    
    # Save Model & Label Encoder
    joblib.dump(clf, f"{output_dir}/pose_classifier.joblib")
    with open(f"{output_dir}/pose_classes.json", "w") as f:
        json.dump(pose_classes, f, indent=2)
        
    return clf, pose_classes, acc

def train_correctness_classifier(df, X, feature_names, pose_classes, output_dir="models", reports_dir="reports"):
    """
    Classifier 2: Correctness Classifier (Right vs. Wrong) with per-pose accuracy reporting.
    """
    print("\n" + "=" * 70)
    print("TRAINING CLASSIFIER 2: CORRECTNESS CLASSIFIER (RIGHT VS. WRONG)")
    print("=" * 70)
    
    y = (df["label"] == "right").astype(int).values # 1 = right, 0 = wrong
    
    # One-hot encode pose to condition correctness model on specific pose
    pose_encoded = pd.get_dummies(df["pose"], columns=pose_classes).astype(np.float32).values
    X_augmented = np.hstack([X, pose_encoded])
    aug_feature_names = feature_names + [f"pose_{p}" for p in pose_classes]
    
    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X_augmented, y, df, test_size=0.2, random_state=42, stratify=df["pose"] + "_" + df["label"]
    )
    
    clf = RandomForestClassifier(n_estimators=200, max_depth=22, min_samples_split=4, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    overall_acc = accuracy_score(y_test, y_pred)
    print(f"\nOverall Correctness Accuracy: {overall_acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=["Wrong", "Right"], digits=4))
    
    # Compute Per-Pose Accuracy
    df_test = df_test.copy()
    df_test["y_true"] = y_test
    df_test["y_pred"] = y_pred
    df_test["correct"] = (df_test["y_true"] == df_test["y_pred"])
    
    per_pose_metrics = []
    print("\n--- Per-Pose Correctness Metrics ---")
    for p in pose_classes:
        sub = df_test[df_test["pose"] == p]
        p_acc = accuracy_score(sub["y_true"], sub["y_pred"])
        p_f1 = f1_score(sub["y_true"], sub["y_pred"], average="macro", zero_division=0)
        p_right_n = (sub["y_true"] == 1).sum()
        p_wrong_n = (sub["y_true"] == 0).sum()
        per_pose_metrics.append({
            "pose": p,
            "test_samples": len(sub),
            "right_samples": p_right_n,
            "wrong_samples": p_wrong_n,
            "accuracy (%)": round(p_acc * 100, 2),
            "macro_f1 (%)": round(p_f1 * 100, 2)
        })
        
    ppm_df = pd.DataFrame(per_pose_metrics)
    print(ppm_df.to_string(index=False))
    
    # Save Report
    with open(f"{reports_dir}/correctness_classifier_report.txt", "w") as f:
        f.write(f"Overall Correctness Accuracy: {overall_acc * 100:.2f}%\n\n")
        f.write("Per-Pose Correctness Evaluation:\n")
        f.write(ppm_df.to_string(index=False))
        f.write("\n\nFull Classification Report:\n")
        f.write(classification_report(y_test, y_pred, target_names=["Wrong", "Right"], digits=4))
        
    # Save Model
    joblib.dump(clf, f"{output_dir}/correctness_classifier.joblib")
    return clf, overall_acc, ppm_df

def train_mistake_classifier(df, X, feature_names, output_dir="models", reports_dir="reports"):
    """
    Classifier 3: Mistake-Type Classifier (Trained exclusively on Wrong samples with normalized categories)
    """
    print("\n" + "=" * 70)
    print("TRAINING CLASSIFIER 3: MISTAKE-TYPE CLASSIFIER (FAULTY BODY PART)")
    print("=" * 70)
    
    wrong_mask = (df["label"] == "wrong")
    df_wrong = df[wrong_mask].copy().reset_index(drop=True)
    X_wrong = X[wrong_mask]
    
    print(f"Total wrong samples for training: {len(df_wrong)}")
    
    # Filter classes with >= 20 samples
    counts = df_wrong["mistake_type_normalized"].value_counts()
    valid_mistakes = counts[counts >= 20].index.tolist()
    print("Mistake categories included:", valid_mistakes)
    
    mask_valid = df_wrong["mistake_type_normalized"].isin(valid_mistakes)
    df_wrong_filtered = df_wrong[mask_valid].reset_index(drop=True)
    X_wrong_filtered = X_wrong[mask_valid]
    
    le_mistake = LabelEncoder()
    y = le_mistake.fit_transform(df_wrong_filtered["mistake_type_normalized"])
    mistake_classes = list(le_mistake.classes_)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_wrong_filtered, y, test_size=0.2, random_state=42, stratify=y
    )
    
    clf = RandomForestClassifier(n_estimators=150, max_depth=18, min_samples_split=5, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    
    print(f"\nMistake Classifier Accuracy: {acc * 100:.2f}% | Macro F1: {macro_f1 * 100:.2f}%\n")
    report = classification_report(y_test, y_pred, target_names=mistake_classes, digits=4, zero_division=0)
    print("Mistake Classification Report:\n", report)
    
    # Save Report
    with open(f"{reports_dir}/mistake_classifier_report.txt", "w") as f:
        f.write(f"Mistake Classifier Accuracy: {acc * 100:.2f}%\n\n")
        f.write(report)
        
    # Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", xticklabels=mistake_classes, yticklabels=mistake_classes)
    plt.title(f"Mistake-Type Confusion Matrix (Acc: {acc*100:.2f}%)")
    plt.xlabel("Predicted Mistake")
    plt.ylabel("Ground Truth Mistake")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(f"{reports_dir}/mistake_confusion_matrix.png", dpi=300)
    plt.close()
    
    # Save Model & Classes
    joblib.dump(clf, f"{output_dir}/mistake_classifier.joblib")
    with open(f"{output_dir}/mistake_classes.json", "w") as f:
        json.dump(mistake_classes, f, indent=2)
        
    return clf, mistake_classes, acc

def generate_pose_rules(df, output_json="models/pose_rules.json"):
    """
    Computes statistical reference distributions (mean, std, min, max, 10th, 90th percentile)
    for each joint angle per pose in the 'Right' steps.
    This creates an interpretable, fine-grained heuristic correction ruleset.
    """
    print("\n" + "=" * 70)
    print("GENERATING REFERENCE ANGLE DISTRIBUTIONS & POSE RULESET")
    print("=" * 70)
    
    df_right = df[df["label"] == "right"].copy()
    poses = sorted(df_right["pose"].unique())
    
    rules = {}
    feature_names = get_feature_names()
    
    for pose in poses:
        sub = df_right[df_right["pose"] == pose]
        pose_kpts = []
        for _, row in sub.iterrows():
            kpts = np.zeros((17, 3), dtype=np.float32)
            for ki, kname in enumerate(COCO_KP_NAMES):
                kpts[ki, 0] = row[f"{kname}_x"]
                kpts[ki, 1] = row[f"{kname}_y"]
                kpts[ki, 2] = row[f"{kname}_conf"]
            feats = extract_pose_features(kpts)
            pose_kpts.append(feats)
            
        feat_df = pd.DataFrame(pose_kpts)
        
        angle_stats = {}
        for ang in ANGLE_NAMES:
            vals = feat_df[ang].values
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals))
            p10 = float(np.percentile(vals, 10))
            p90 = float(np.percentile(vals, 90))
            
            angle_stats[ang] = {
                "mean": round(mean_v, 1),
                "std": round(std_v, 1),
                "target_min": round(max(0.0, p10 - 5.0), 1),
                "target_max": round(min(180.0, p90 + 5.0), 1),
                "optimal_range": [round(p10, 1), round(p90, 1)]
            }
            
        rules[pose] = {
            "sample_count": len(sub),
            "angles": angle_stats
        }
        
    with open(output_json, "w") as f:
        json.dump(rules, f, indent=2)
        
    print(f"Pose ruleset saved to: {output_json}")
    return rules

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    
    df_valid, X_feats, feature_names = load_and_prepare_dataset()
    
    clf_pose, pose_classes, pose_acc = train_pose_classifier(df_valid, X_feats, feature_names)
    clf_corr, corr_acc, ppm_df = train_correctness_classifier(df_valid, X_feats, feature_names, pose_classes)
    clf_mistake, mistake_classes, mistake_acc = train_mistake_classifier(df_valid, X_feats, feature_names)
    rules = generate_pose_rules(df_valid)
    
    print("\n" + "=" * 70)
    print("ALL CLASSIFIERS TRAINED & EVALUATED SUCCESSFULLY!")
    print(f"1. Pose Classifier:        {pose_acc * 100:.2f}%")
    print(f"2. Correctness Classifier: {corr_acc * 100:.2f}%")
    print(f"3. Mistake Classifier:     {mistake_acc * 100:.2f}%")
    print("=" * 70)

if __name__ == "__main__":
    main()
