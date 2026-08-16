#!/usr/bin/env python3
"""
Step 1 — Dataset Manifest & Label Normalization
Walks the Mendeley Yoga Postures Dataset and builds a structured manifest table.
"""

import os
import re
import pandas as pd
from pathlib import Path

def normalize_mistake_type(raw_mistake: str) -> str:
    """
    Normalizes compound mistake types:
    - Splits on ' and '
    - Converts to lowercase
    - Strips trailing 's'
    - Sorts alphabetically
    - Rejoins with ' and '
    - Capitalizes each word (Title Case)
    """
    if not raw_mistake or raw_mistake.strip() == "":
        return "None"
    
    parts = [p.strip() for p in raw_mistake.split(" and ")]
    norm_parts = []
    for p in parts:
        cleaned = p.lower()
        if cleaned.endswith("s"):
            cleaned = cleaned[:-1]
        norm_parts.append(cleaned)
    norm_parts.sort()
    rejoined = " and ".join(norm_parts)
    return rejoined.title()

def parse_step_folder(folder_name: str, is_right: bool):
    """
    Extracts step number and raw mistake type from folder name using regex.
    """
    # Pattern: 'step' followed by digits, optional dash, then remainder
    m = re.search(r'step\s*(\d+)\s*-?\s*(.*)$', folder_name, re.IGNORECASE)
    step_num = 1
    raw_mistake = ""
    if m:
        step_num = int(m.group(1))
        if not is_right:
            raw_mistake = m.group(2).strip()
    return step_num, raw_mistake

def build_manifest(data_root="data/Yoga Postures Dataset/Images", output_csv="data/manifest.csv"):
    data_path = Path(data_root)
    if not data_path.exists():
        raise FileNotFoundError(f"Data root not found at: {data_path.resolve()}")
    
    records = []
    poses = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    print(f"Found {len(poses)} pose categories: {', '.join(poses)}\n")
    
    for pose in poses:
        pose_dir = data_path / pose
        for step_category in ["Right Steps", "Wrong Steps"]:
            cat_dir = pose_dir / f"{pose} {step_category}"
            if not cat_dir.exists():
                continue
            
            is_right = (step_category == "Right Steps")
            label = "right" if is_right else "wrong"
            
            step_folders = sorted([sf for sf in cat_dir.iterdir() if sf.is_dir()])
            for sf in step_folders:
                step_num, raw_mistake = parse_step_folder(sf.name, is_right)
                norm_mistake = normalize_mistake_type(raw_mistake) if not is_right else "None"
                
                # Collect image files
                img_files = sorted([
                    f for f in sf.iterdir() 
                    if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png"]
                ])
                
                for img_p in img_files:
                    # Store relative path from workspace root
                    rel_path = str(img_p.relative_to(Path(".")))
                    records.append({
                        "filepath": rel_path,
                        "pose": pose,
                        "label": label,
                        "step_number": step_num,
                        "step_folder": sf.name,
                        "mistake_type_raw": raw_mistake if not is_right else "None",
                        "mistake_type_normalized": norm_mistake
                    })
    
    df = pd.DataFrame(records)
    print("=" * 70)
    print(f"MANIFEST SUMMARY: Total images processed: {len(df)}")
    print("=" * 70)
    
    # Check count
    assert len(df) == 11206, f"Expected 11,206 images, but parsed {len(df)}"
    
    # Per-pose & label counts
    pivot = pd.crosstab(df["pose"], df["label"], margins=True)
    print("\n--- Image Counts per Pose & Label ---")
    print(pivot)
    
    # Mistake Normalization Table
    wrong_df = df[df["label"] == "wrong"]
    mapping_df = wrong_df.groupby(["mistake_type_raw", "mistake_type_normalized"]).size().reset_index(name="count")
    print("\n--- Mistake Normalization Mapping & Frequencies ---")
    print(mapping_df.to_string(index=False))
    
    # Normalized Mistake Class Counts
    print("\n--- Normalized Mistake Class Distribution ---")
    norm_counts = wrong_df["mistake_type_normalized"].value_counts()
    print(norm_counts.to_string())
    
    # Save CSV
    os.makedirs(Path(output_csv).parent, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\nManifest saved successfully to: {output_csv}")
    return df

if __name__ == "__main__":
    build_manifest()
