# YogAI — Real-Time Yoga Pose Correction & AI Posture Coach 🧘

[![Vite](https://img.shields.io/badge/Vite-5.4-646CFF?logo=vite&logoColor=white)](https://vitejs.dev/)
[![React](https://img.shields.io/badge/React-18.3-61DAFB?logo=react&logoColor=white)](https://reactjs.org/)
[![ONNX Runtime Web](https://img.shields.io/badge/ONNX_Runtime-WebAssembly-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Tailwind CSS](https://img.shields.io/badge/TailwindCSS-3.4-38B2AC?logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-grade, 100% client-side yoga posture detection and real-time correction application. Built with **YOLO26-Pose**, **ONNX Runtime Web (WASM)**, and lightweight decision tree ensembles running directly in your browser.

> **100% On-Device Privacy**: All video frame processing, skeleton keypoint tracking, and angle evaluations happen entirely within your local browser's WebAssembly sandbox. Zero video streams or biometric keypoints are transmitted to any cloud server.

---

## 🌟 Key Features

- **Real-Time Skeleton Tracking**: Tracks 17 COCO anatomical keypoints at 30+ FPS using client-side `yolo26n-pose.onnx`.
- **4-Way Rotation Sweep Normalization**: Overcomes model blindness to inverted and reclining yoga poses (*Sarvangasana*, *Viparita Karani*, *Anantasana*).
- **Multi-Class Pose Recognition**: Identifies 10 distinct yoga asanas with instant auto-detection or manual target selection.
- **Biomechanical Angle Analysis**: Evaluates 14 primary joint angles, spinal tilt, and bilateral asymmetries against statistical reference distributions ($10^{\text{th}}-90^{\text{th}}$ percentiles).
- **Actionable Corrective Feedback**: Provides specific, real-time guidance (e.g. *"Extend left knee by ~24°"*).
- **Audio Voice Coach**: Hands-free voice feedback using the browser's Web Speech API.
- **Flexible Video Inputs**: Supports live webcams, custom video uploads, and built-in academic dataset clips.

---

## 📊 Model Performance & Dataset Metrics

Trained and evaluated on the **Mendeley "Yoga for All" Dataset** (11,206 images across 10 poses):

- **Keypoint Detection Rate**: **98.63%** across 11,206 images (YOLO26-Pose 4-way sweep).
- **Correctness Classifier (Right vs. Wrong)**: **83.90% Overall Accuracy** (Up to **97.86%** on complex poses like *Sarvangasana*).
- **Mistake-Type Classifier**: **72.88% Accuracy** on normalized fault categories (*Hand*, *Leg*, *Knee*, *Neck*, etc.).
- **In-Browser Classifier Inference Latency**: **<0.2 ms** (pure JavaScript decision trees).

| Pose Name | Total Samples | Detection Rate (%) | Correctness Accuracy (%) |
| :--- | :---: | :---: | :---: |
| **Anantasana** | 1,175 | 99.49% | 79.49% |
| **Ardhakati Chakrasana** | 927 | 100.00% | 74.05% |
| **Bhujangasana** | 1,163 | 96.04% | 86.61% |
| **Kati Chakrasana** | 545 | 100.00% | 72.48% |
| **Marjariasana** | 1,593 | 99.94% | 74.29% |
| **Parvatasana** | 2,777 | 97.01% | 85.34% |
| **Sarvangasana** | 706 | 99.29% | 97.86% |
| **Tadasana** | 1,434 | 100.00% | 91.99% |
| **Vajrasana** | 151 | 99.34% | 76.67% |
| **Viparita Karani** | 735 | 98.37% | 95.83% |

---

## 🚀 Quick Start (Local Development)

### 1. Prerequisites
- [Node.js](https://nodejs.org/) (v18+)
- Python 3.10+ with PyTorch & Ultralytics (only if re-running offline training pipelines)

### 2. Run Frontend Web App
```bash
# Navigate to the frontend directory
cd frontend

# Install dependencies
npm install

# Start Vite local development server
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) in your browser.

---

## 🛠️ Offline Pipeline Architecture

```
├── data/                      # Manifest and extracted keypoints CSVs
├── models/                    # Trained classifier weights and pose_rules.json
├── reports/                   # Performance reports and spot-check visual overlays
│   └── spot_checks/           # Skeleton inspection grids across 10 poses
├── scripts/
│   ├── 01_build_manifest.py    # Manifest generator & label normalizer
│   ├── 02_extract_keypoints.py # Memory-safe 4-way rotation keypoint extraction
│   ├── 03_train_classifiers.py # ML training (Pose, Correctness, Mistake models)
│   └── 04_export_models.py     # ONNX & JSON tree exporter
├── src/
│   └── features.py            # 48-feature engineering module (Python parity)
└── frontend/                  # React + Vite client-side web application
    ├── public/models/         # Exported ONNX model, WASM binaries, & rulesets
    └── src/
        ├── components/        # UI Cards, SkeletonCanvas, FeedbackPanel, HUD
        └── utils/             # ONNX runner, feature extractor, and tree engine
```

---

## ☁️ Deployment on Vercel

The application is structured for instant zero-configuration deployment on [Vercel](https://vercel.com/):

- **Root Directory**: `frontend` (or set Root Directory to `frontend` in Vercel project settings).
- **Framework Preset**: `Vite`.
- **Build Command**: `npm run build`
- **Output Directory**: `dist`

---

## 📜 Dataset Citation

```bibtex
@article{mendeley_yoga_2023,
  title={Yoga Postures Dataset for Yoga Pose Identification and Correction},
  author={Mendeley Data contributors},
  year={2023},
  publisher={Mendeley Data},
  doi={10.17632/834vs9852f.1}
}
```

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
