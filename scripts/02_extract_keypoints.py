#!/usr/bin/env python3
"""
Step 2 — Keypoint Extraction with 4-Way Rotation Sweep & Visual Quality Spot-Checks
Extracts 17 COCO keypoints using pretrained YOLO26-Pose (yolo26m-pose.pt) on RTX 5060 Ti GPU.
Addresses inverted and reclining yoga poses via 4-way rotation sweep (0°, 90°, 180°, 270°).

Memory-Safe Architecture:
- Explicitly deletes intermediate image arrays and prediction tensors.
- Incremental atomic checkpointing to disk every 100 images (.tmp -> rename).
- Garbage collection (gc.collect()) and CUDA cache clearing (torch.cuda.empty_cache()).
- Real-time RAM (RSS) and GPU VRAM monitoring via psutil.
- Seamless resumability from existing checkpoint files.
"""

import os
import gc
import sys
import json
import random
import time
from pathlib import Path

# Provide clear diagnostic if executed with unconfigured Python interpreter
try:
    import psutil
    import cv2
    import numpy as np
    import pandas as pd
    from tqdm import tqdm
    from ultralytics import YOLO
    import torch
except ImportError as err:
    sys.stderr.write(
        f"\n[Environment Error] Missing required package: {err}\n"
        "Please ensure the 'lerobot' conda environment is activated:\n"
        "  conda activate lerobot\n"
        "or run using:\n"
        "  /home/intralab/miniforge3/envs/lerobot/bin/python " + sys.argv[0] + "\n\n"
    )
    sys.exit(1)

# COCO 17 Keypoints connections for skeleton rendering
COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),             # Head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),    # Arms
    (5, 11), (6, 12), (11, 12),                 # Torso
    (11, 13), (13, 15), (12, 14), (14, 16)      # Legs
]

COCO_KP_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

def get_memory_info():
    """Returns current process RAM RSS (MB) and PyTorch GPU VRAM allocated (MB)."""
    ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    gpu_mb = (torch.cuda.memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0
    return ram_mb, gpu_mb

def save_atomic_json(data: dict, target_path: str):
    """Atomically saves dictionary to JSON via temporary file swap."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".json.tmp")
    with open(tmp_path, "w") as f:
        json.dump(data, f)
    tmp_path.replace(target)

def inverse_rotate_keypoints(kpts: np.ndarray, rot_deg: int, orig_w: int, orig_h: int) -> np.ndarray:
    """
    Invert keypoint coordinates from rotated space back to original image space.
    kpts shape: (17, 3) where columns are [x, y, conf]
    """
    kpts_out = kpts.copy()
    if rot_deg == 0:
        return kpts_out
    elif rot_deg == 90:  # 90 deg clockwise (rot_w = orig_h, rot_h = orig_w)
        kpts_out[:, 0] = kpts[:, 1]
        kpts_out[:, 1] = (orig_h - 1) - kpts[:, 0]
    elif rot_deg == 180:  # 180 deg
        kpts_out[:, 0] = (orig_w - 1) - kpts[:, 0]
        kpts_out[:, 1] = (orig_h - 1) - kpts[:, 1]
    elif rot_deg == 270:  # 270 deg clockwise / 90 counter-clockwise
        kpts_out[:, 0] = (orig_w - 1) - kpts[:, 1]
        kpts_out[:, 1] = kpts[:, 0]
    return kpts_out

def draw_skeleton(img: np.ndarray, kpts: np.ndarray, title: str = "", conf_thresh: float = 0.2) -> np.ndarray:
    """Renders 17 COCO keypoints and connecting bones onto an image with glow effect."""
    vis = img.copy()
    bone_color = (0, 255, 128)  # green-cyan in BGR
    joint_color = (255, 100, 0) # deep cyan/orange in BGR
    
    for p1_idx, p2_idx in COCO_SKELETON:
        c1 = kpts[p1_idx, 2]
        c2 = kpts[p2_idx, 2]
        if c1 >= conf_thresh and c2 >= conf_thresh:
            pt1 = (int(round(kpts[p1_idx, 0])), int(round(kpts[p1_idx, 1])))
            pt2 = (int(round(kpts[p2_idx, 0])), int(round(kpts[p2_idx, 1])))
            cv2.line(vis, pt1, pt2, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.line(vis, pt1, pt2, bone_color, 2, cv2.LINE_AA)
            
    for i in range(17):
        c = kpts[i, 2]
        if c >= conf_thresh:
            pt = (int(round(kpts[i, 0])), int(round(kpts[i, 1])))
            cv2.circle(vis, pt, 4, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(vis, pt, 3, (0, 255, 255) if i in [5,6,11,12] else joint_color, -1, cv2.LINE_AA)
            
    if title:
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(vis, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        
    return vis

def run_extraction(manifest_path="data/manifest.csv",
                   output_json="data/extracted_keypoints.json",
                   output_csv="data/extracted_keypoints.csv",
                   model_name="yolo26m-pose.pt",
                   batch_size=32,
                   conf_thresh=0.1,
                   checkpoint_interval=100,
                   force_fresh=False):
    
    print("=" * 75)
    print(f"STEP 2: MEMORY-SAFE KEYPOINT EXTRACTION (YOLO26-Pose: {model_name})")
    print("=" * 75)
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Target Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    initial_ram, initial_gpu = get_memory_info()
    print(f"Initial Memory — RAM RSS: {initial_ram:.1f} MB | GPU VRAM: {initial_gpu:.1f} MB")
    
    print(f"Loading YOLO26-Pose model '{model_name}'...")
    model = YOLO(model_name)
    
    df = pd.read_csv(manifest_path)
    total_manifest = len(df)
    print(f"Loaded manifest with {total_manifest} images.")
    
    # Check for existing checkpoint
    results_dict = {}
    if os.path.exists(output_json) and not force_fresh:
        try:
            with open(output_json, "r") as f:
                results_dict = json.load(f)
            print(f"Resuming from checkpoint: {len(results_dict)} / {total_manifest} images already processed.")
        except Exception as e:
            print(f"Could not load checkpoint: {e}. Starting fresh.")
            results_dict = {}

    to_process_indices = [idx for idx, row in df.iterrows() if row["filepath"] not in results_dict]
    print(f"Remaining images to extract: {len(to_process_indices)}")
    
    if len(to_process_indices) == 0:
        print("All images in manifest are already processed!")
    
    rotations = [0, 90, 180, 270]
    cv_rot_codes = {
        0: None,
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE
    }
    
    processed_since_checkpoint = 0
    pbar = tqdm(total=total_manifest, initial=len(results_dict), desc="Extracting Keypoints")
    
    # Batch processing with memory release
    for i in range(0, len(to_process_indices), batch_size):
        batch_idx_chunk = to_process_indices[i : i + batch_size]
        batch_records = [df.iloc[idx] for idx in batch_idx_chunk]
        
        batch_imgs_4rot = [] # List of rotated numpy images
        batch_meta = []      # (record, orig_w, orig_h, rot_deg)
        
        for rec in batch_records:
            fp = rec["filepath"]
            img = cv2.imread(fp)
            if img is None:
                # Record failed read
                results_dict[fp] = {
                    "filepath": fp,
                    "pose": rec["pose"],
                    "label": rec["label"],
                    "step_number": int(rec["step_number"]) if pd.notna(rec.get("step_number")) else 1,
                    "mistake_type_raw": str(rec["mistake_type_raw"]) if pd.notna(rec.get("mistake_type_raw")) else "None",
                    "mistake_type_normalized": str(rec["mistake_type_normalized"]) if pd.notna(rec.get("mistake_type_normalized")) else "None",
                    "detected": False,
                    "best_rotation": 0,
                    "mean_conf": 0.0,
                    "min_conf": 0.0,
                    "keypoints": [[0.0, 0.0, 0.0] for _ in range(17)]
                }
                pbar.update(1)
                processed_since_checkpoint += 1
                continue
                
            orig_h, orig_w = img.shape[:2]
            
            for rot_deg in rotations:
                if rot_deg == 0:
                    rot_img = img.copy()
                else:
                    rot_img = cv2.rotate(img, cv_rot_codes[rot_deg])
                batch_imgs_4rot.append(rot_img)
                batch_meta.append((rec, orig_w, orig_h, rot_deg))
                
            del img  # Release raw image immediately
            
        if not batch_imgs_4rot:
            continue
            
        # Run YOLO26-Pose inference in batch on GPU
        preds = model(batch_imgs_4rot, conf=conf_thresh, device=device, verbose=False)
        
        # Group predictions by original image (4 rotations each)
        for chunk_start in range(0, len(batch_imgs_4rot), 4):
            img_preds = preds[chunk_start : chunk_start + 4]
            img_metas = batch_meta[chunk_start : chunk_start + 4]
            rec = img_metas[0][0]
            orig_w, orig_h = img_metas[0][1], img_metas[0][2]
            fp = rec["filepath"]
            
            best_mean_conf = -1.0
            best_rot = 0
            best_kpts_orig = np.zeros((17, 3), dtype=np.float32)
            detected = False
            
            for rot_idx, (p_res, (_, _, _, rot_deg)) in enumerate(zip(img_preds, img_metas)):
                if p_res.keypoints is not None and len(p_res.keypoints.data) > 0:
                    all_kpts = p_res.keypoints.data.cpu().numpy() # shape: (N, 17, 3) or (N, 17, 2)
                    
                    if all_kpts.ndim == 3 and all_kpts.shape[-1] >= 3:
                        mean_confs = all_kpts[:, :, 2].mean(axis=1)
                    elif hasattr(p_res.keypoints, 'conf') and p_res.keypoints.conf is not None:
                        confs = p_res.keypoints.conf.cpu().numpy()
                        mean_confs = confs.mean(axis=1)
                        all_kpts = np.dstack([all_kpts[:, :, :2], confs])
                    else:
                        mean_confs = np.ones(len(all_kpts), dtype=np.float32)
                        
                    if len(mean_confs) > 0:
                        best_person_idx = int(np.argmax(mean_confs))
                        kpts_rot = all_kpts[best_person_idx]
                        mean_conf = float(mean_confs[best_person_idx])
                        
                        if mean_conf > best_mean_conf:
                            best_mean_conf = mean_conf
                            best_rot = rot_deg
                            best_kpts_orig = inverse_rotate_keypoints(kpts_rot, rot_deg, orig_w, orig_h)
                            detected = True
                        
            min_conf = float(best_kpts_orig[:, 2].min()) if detected else 0.0
            mean_conf = float(best_kpts_orig[:, 2].mean()) if detected else 0.0
            
            results_dict[fp] = {
                "filepath": fp,
                "pose": rec["pose"],
                "label": rec["label"],
                "step_number": int(rec["step_number"]) if pd.notna(rec.get("step_number")) else 1,
                "mistake_type_raw": str(rec["mistake_type_raw"]) if pd.notna(rec.get("mistake_type_raw")) else "None",
                "mistake_type_normalized": str(rec["mistake_type_normalized"]) if pd.notna(rec.get("mistake_type_normalized")) else "None",
                "detected": bool(detected),
                "best_rotation": int(best_rot),
                "mean_conf": float(mean_conf),
                "min_conf": float(min_conf),
                "keypoints": [[float(k[0]), float(k[1]), float(k[2])] for k in best_kpts_orig]
            }
            
            pbar.update(1)
            processed_since_checkpoint += 1
            
        # Clean up batch memory
        del batch_imgs_4rot
        del batch_meta
        del preds
        
        # Periodic memory-safe checkpointing
        if processed_since_checkpoint >= checkpoint_interval:
            save_atomic_json(results_dict, output_json)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            ram_mb, gpu_mb = get_memory_info()
            pbar.set_postfix({"RAM_MB": f"{ram_mb:.0f}", "GPU_MB": f"{gpu_mb:.0f}"})
            processed_since_checkpoint = 0
            
    # Final atomic checkpoint save
    save_atomic_json(results_dict, output_json)
    pbar.close()
    
    final_ram, final_gpu = get_memory_info()
    print(f"\nExtraction complete! Final Memory — RAM RSS: {final_ram:.1f} MB | GPU VRAM: {final_gpu:.1f} MB")
    
    # Convert results to DataFrame and save CSV
    print(f"Compiling keypoints to CSV: {output_csv}...")
    rows = []
    for fp, item in results_dict.items():
        row = {
            "filepath": item["filepath"],
            "pose": item["pose"],
            "label": item["label"],
            "step_number": item["step_number"],
            "mistake_type_raw": item["mistake_type_raw"],
            "mistake_type_normalized": item["mistake_type_normalized"],
            "detected": item["detected"],
            "best_rotation": item["best_rotation"],
            "mean_conf": item["mean_conf"],
            "min_conf": item["min_conf"]
        }
        for ki, (kx, ky, kc) in enumerate(item["keypoints"]):
            kname = COCO_KP_NAMES[ki]
            row[f"{kname}_x"] = kx
            row[f"{kname}_y"] = ky
            row[f"{kname}_conf"] = kc
        rows.append(row)
        
    df_out = pd.DataFrame(rows)
    df_out.to_csv(output_csv, index=False)
    print(f"Saved keypoints dataset CSV ({len(df_out)} rows) to: {output_csv}")
    
    # Print Detection Metrics
    print("\n" + "=" * 75)
    print("EXTRACTION SUMMARY & ROTATION SWEEP METRICS")
    print("=" * 75)
    total_imgs = len(df_out)
    detected_count = df_out["detected"].sum()
    print(f"Total images: {total_imgs}")
    print(f"Successfully detected: {detected_count} ({detected_count / total_imgs * 100:.2f}%)")
    print(f"Overall Mean Keypoint Confidence: {df_out['mean_conf'].mean():.4f}")
    
    print("\n--- Per-Pose Detection Rate & Mean Confidence ---")
    pose_summary = df_out.groupby("pose").agg(
        total=("detected", "count"),
        detected=("detected", "sum"),
        mean_conf=("mean_conf", "mean")
    )
    pose_summary["rate (%)"] = (pose_summary["detected"] / pose_summary["total"] * 100).round(2)
    print(pose_summary[["total", "detected", "rate (%)", "mean_conf"]].to_string())
    
    print("\n--- Selected Rotation Distribution per Pose ---")
    rot_crosstab = pd.crosstab(df_out["pose"], df_out["best_rotation"])
    print(rot_crosstab)
    
    # Generate Visual Spot-Checks
    generate_spot_checks(results_dict)
    return df_out

def generate_spot_checks(results_dict, output_dir="reports/spot_checks", tile_size=(360, 360)):
    """Generates visual inspection grids with skeleton overlays for all 10 poses."""
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nGenerating visual spot-check skeleton grids in: {output_dir}...")
    
    by_pose = {}
    for fp, item in results_dict.items():
        p = item["pose"]
        by_pose.setdefault(p, []).append(item)
        
    summary_tiles = []
    
    for pose, items in sorted(by_pose.items()):
        rights = [it for it in items if it["label"] == "right" and it["detected"]]
        wrongs = [it for it in items if it["label"] == "wrong" and it["detected"]]
        
        sample_rights = random.sample(rights, min(4, len(rights))) if rights else []
        sample_wrongs = random.sample(wrongs, min(4, len(wrongs))) if wrongs else []
        
        sampled = sample_rights + sample_wrongs
        if not sampled:
            continue
            
        drawn_imgs = []
        for it in sampled:
            img = cv2.imread(it["filepath"])
            if img is None:
                continue
            kpts = np.array(it["keypoints"], dtype=np.float32)
            rot = it["best_rotation"]
            mistake_str = str(it.get("mistake_type_normalized", ""))
            if mistake_str in ["nan", "None", ""]:
                mistake_str = "Mistake"
            tag = f"{it['label'].upper()} | {mistake_str} (rot {rot}°)" if it["label"] == "wrong" else f"RIGHT (rot {rot}°)"
            vis = draw_skeleton(img, kpts, title=tag)
            # Uniformly resize tile to prevent dimension mismatch during np.hstack/np.vstack
            vis_resized = cv2.resize(vis, tile_size, interpolation=cv2.INTER_AREA)
            drawn_imgs.append(vis_resized)
            
        if not drawn_imgs:
            continue
            
        while len(drawn_imgs) < 8:
            blank = np.zeros((tile_size[1], tile_size[0], 3), dtype=np.uint8)
            drawn_imgs.append(blank)
            
        row1 = np.hstack(drawn_imgs[:4])
        row2 = np.hstack(drawn_imgs[4:8])
        grid = np.vstack([row1, row2])
        
        header = np.zeros((36, grid.shape[1], 3), dtype=np.uint8)
        cv2.putText(header, f"Pose: {pose} (Spot-Check Overlay: 4 Right, 4 Wrong)", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        full_pose_img = np.vstack([header, grid])
        
        save_path = os.path.join(output_dir, f"spot_check_{pose.replace(' ', '_')}.jpg")
        cv2.imwrite(save_path, full_pose_img)
        summary_tiles.append(drawn_imgs[0])
        
    if len(summary_tiles) >= 10:
        row1 = np.hstack(summary_tiles[:5])
        row2 = np.hstack(summary_tiles[5:10])
        summary_grid = np.vstack([row1, row2])
        header = np.zeros((40, summary_grid.shape[1], 3), dtype=np.uint8)
        cv2.putText(header, "Yoga Pose Detection v2 — Spot-Check Summary Across 10 Poses", (20, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 200), 2, cv2.LINE_AA)
        final_summary = np.vstack([header, summary_grid])
        cv2.imwrite(os.path.join(output_dir, "summary_grid.jpg"), final_summary)
        print(f"Summary composite grid saved to: {os.path.join(output_dir, 'summary_grid.jpg')}")
        
    print("Visual spot-checks successfully generated.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract keypoints using YOLO26-Pose (Memory-Safe)")
    parser.add_argument("--model", type=str, default="yolo26m-pose.pt", help="YOLO26-Pose model weights")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for GPU inference")
    parser.add_argument("--checkpoint-interval", type=int, default=100, help="Save checkpoint every N images")
    parser.add_argument("--force-fresh", action="store_true", help="Start extraction fresh from beginning")
    args = parser.parse_args()
    
    run_extraction(
        model_name=args.model,
        batch_size=args.batch_size,
        checkpoint_interval=args.checkpoint_interval,
        force_fresh=args.force_fresh
    )

