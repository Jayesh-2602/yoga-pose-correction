import React, { useState, useEffect, useRef } from 'react';
import confetti from 'canvas-confetti';
import Header from './components/Header';
import PoseSelector, { YOGA_POSES_METADATA } from './components/PoseSelector';
import SkeletonCanvas from './components/SkeletonCanvas';
import FeedbackPanel from './components/FeedbackPanel';
import DemoVideoControls, { SAMPLE_VIDEOS } from './components/DemoVideoControls';

import { initYoloPoseModel, detectPoseKeypoints } from './utils/onnxPose';
import { extractPoseFeatures, evaluatePoseDeviations } from './utils/poseAngles';
import { FastRandomForest } from './utils/treeClassifier';

export default function App() {
  // Mode & UI State
  const [activeMode, setActiveMode] = useState('sample'); // 'sample' | 'webcam' | 'upload'
  const [selectedPose, setSelectedPose] = useState('Tadasana');
  const [isAutoMode, setIsAutoMode] = useState(false);
  const [audioEnabled, setAudioEnabled] = useState(false);

  // Model & Rules State
  const [rules, setRules] = useState(null);
  const [poseClassifier, setPoseClassifier] = useState(null);
  const [correctnessClassifier, setCorrectnessClassifier] = useState(null);
  const [mistakeClassifier, setMistakeClassifier] = useState(null);
  const [isModelReady, setIsModelReady] = useState(false);
  const [modelLoadingError, setModelLoadingError] = useState(null);

  // Live Detection State
  const [keypoints, setKeypoints] = useState([]);
  const [confidence, setConfidence] = useState(0);
  const [detected, setDetected] = useState(false);
  const [detectedPose, setDetectedPose] = useState('');
  const [isCorrect, setIsCorrect] = useState(true);
  const [mistakeType, setMistakeType] = useState('None');
  const [score, setScore] = useState(100);
  const [faults, setFaults] = useState([]);
  const [jointStatuses, setJointStatuses] = useState({});

  // Performance Telemetry
  const [fps, setFps] = useState(0);
  const [latencyMs, setLatencyMs] = useState(0);

  // Video Elements & Playback
  const videoRef = useRef(null);
  const fileInputRef = useRef(null);
  const [selectedSampleVideo, setSelectedSampleVideo] = useState(SAMPLE_VIDEOS[0]);
  const [isPlaying, setIsPlaying] = useState(true);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [uploadedVideoUrl, setUploadedVideoUrl] = useState(null);
  const [videoDimensions, setVideoDimensions] = useState({ width: 640, height: 480 });

  // Voice synthesis & Confetti tracking
  const lastSpokenTimeRef = useRef(0);
  const lastSpeechTextRef = useRef('');
  const perfectScoreHoldCountRef = useRef(0);
  const isProcessingFrameRef = useRef(false);
  const frameCountRef = useRef(0);
  const lastFpsCalcTimeRef = useRef(performance.now());

  // 1. Initialize Models & Rules on Mount
  useEffect(() => {
    async function loadAllModels() {
      try {
        console.log('[App] Loading models and rulesets...');
        const [rulesRes, poseClfRes, corrClfRes, mistakeClfRes] = await Promise.all([
          fetch('/models/pose_rules.json').then(r => r.json()),
          fetch('/models/pose_classifier.json').then(r => r.json()),
          fetch('/models/correctness_classifier.json').then(r => r.json()),
          fetch('/models/mistake_classifier.json').then(r => r.json())
        ]);

        setRules(rulesRes);
        setPoseClassifier(new FastRandomForest(poseClfRes));
        setCorrectnessClassifier(new FastRandomForest(corrClfRes));
        setMistakeClassifier(new FastRandomForest(mistakeClfRes));

        // Load YOLO26-Pose ONNX WASM model
        await initYoloPoseModel('/models/yolo26n-pose.onnx');

        setIsModelReady(true);
        console.log('[App] All AI models and rulesets initialized successfully!');
      } catch (err) {
        console.error('[App] Failed to load models:', err);
        setModelLoadingError(err.message);
      }
    }
    loadAllModels();
  }, []);

  // 2. Handle Webcam Stream Setup
  useEffect(() => {
    let stream = null;
    if (activeMode === 'webcam') {
      navigator.mediaDevices
        ?.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } })
        .then((s) => {
          stream = s;
          if (videoRef.current) {
            videoRef.current.srcObject = stream;
            videoRef.current.play();
            setIsPlaying(true);
          }
        })
        .catch((err) => {
          console.warn('[Webcam] Could not open camera, switching to demo clips:', err);
          setActiveMode('sample');
        });
    } else {
      if (videoRef.current && videoRef.current.srcObject) {
        const tracks = videoRef.current.srcObject.getTracks();
        tracks.forEach(t => t.stop());
        videoRef.current.srcObject = null;
      }
    }

    return () => {
      if (stream) {
        stream.getTracks().forEach(t => t.stop());
      }
    };
  }, [activeMode]);

  // 3. Audio Voice Coach
  const speakFeedback = (text) => {
    if (!audioEnabled || !('speechSynthesis' in window)) return;
    const now = Date.now();
    // Debounce to speak max once every 4.5 seconds and only if text changed
    if (now - lastSpokenTimeRef.current > 4500 && text !== lastSpeechTextRef.current) {
      lastSpokenTimeRef.current = now;
      lastSpeechTextRef.current = text;
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 1.05;
      utterance.pitch = 1.0;
      window.speechSynthesis.speak(utterance);
    }
  };

  // 4. Main Real-Time Inference Loop
  useEffect(() => {
    let animId = null;

    const processFrame = async () => {
      const video = videoRef.current;

      if (video && video.readyState >= 2 && !video.paused && !video.ended && !isProcessingFrameRef.current) {
        isProcessingFrameRef.current = true;

        const w = video.videoWidth || 640;
        const h = video.videoHeight || 480;
        if (w !== videoDimensions.width || h !== videoDimensions.height) {
          setVideoDimensions({ width: w, height: h });
        }

        // Run YOLO26-Pose detection
        const poseResult = await detectPoseKeypoints(video, w, h);

        if (poseResult && poseResult.detected && poseResult.keypoints.length === 17) {
          setKeypoints(poseResult.keypoints);
          setConfidence(poseResult.confidence);
          setDetected(true);
          setLatencyMs(poseResult.latencyMs);

          // Extract 48 engineered features
          const { features, vector } = extractPoseFeatures(poseResult.keypoints);

          // 1. Pose Classifier prediction
          let activePose = selectedPose;
          if (poseClassifier) {
            const posePred = poseClassifier.predictProba(vector);
            setDetectedPose(posePred.label);
            if (isAutoMode && posePred.confidence > 0.4) {
              activePose = posePred.label;
              setSelectedPose(posePred.label);
            }
          }

          // 2. Correctness Classifier prediction
          let modelCorrect = true;
          if (correctnessClassifier && poseClassifier) {
            // One-hot append pose to features
            const poseClasses = ['Anantasana', 'Ardhakati Chakrasana', 'Bhujangasana', 'Kati Chakrasana', 'Marjariasana', 'Parvatasana', 'Sarvangasana', 'Tadasana', 'Vajrasana', 'Viparita Karani'];
            const augVec = new Float32Array(vector.length + poseClasses.length);
            augVec.set(vector, 0);
            const poseIdx = poseClasses.indexOf(activePose);
            if (poseIdx !== -1) augVec[vector.length + poseIdx] = 1.0;

            const corrPred = correctnessClassifier.predictProba(augVec);
            modelCorrect = corrPred.label === 'Right' || corrPred.confidence < 0.6;
          }

          // 3. Mistake Classifier prediction
          if (mistakeClassifier && !modelCorrect) {
            const mistakePred = mistakeClassifier.predictProba(vector);
            setMistakeType(mistakePred.label);
          } else {
            setMistakeType('None');
          }

          // 4. Heuristic Angle Deviations from pose_rules.json
          const evalResult = evaluatePoseDeviations(activePose, features, rules);
          setScore(evalResult.score);
          setFaults(evalResult.faults);
          setJointStatuses(evalResult.jointStatuses);
          setIsCorrect(evalResult.score >= 80 && modelCorrect);

          // Voice guidance
          if (evalResult.faults.length > 0) {
            speakFeedback(evalResult.faults[0].suggestion);
            perfectScoreHoldCountRef.current = 0;
          } else if (evalResult.score >= 90) {
            perfectScoreHoldCountRef.current += 1;
            if (perfectScoreHoldCountRef.current === 15) {
              // Confetti celebration when perfect posture held!
              confetti({ particleCount: 75, spread: 70, origin: { y: 0.6 } });
              speakFeedback('Perfect posture! Hold steady and breathe.');
            }
          }
        } else {
          setDetected(false);
        }

        // Calculate FPS
        frameCountRef.current += 1;
        const now = performance.now();
        if (now - lastFpsCalcTimeRef.current >= 1000) {
          setFps(Math.round((frameCountRef.current * 1000) / (now - lastFpsCalcTimeRef.current)));
          frameCountRef.current = 0;
          lastFpsCalcTimeRef.current = now;
        }

        isProcessingFrameRef.current = false;
      }

      animId = requestAnimationFrame(processFrame);
    };

    animId = requestAnimationFrame(processFrame);
    return () => {
      if (animId) cancelAnimationFrame(animId);
    };
  }, [isModelReady, selectedPose, isAutoMode, rules, poseClassifier, correctnessClassifier, mistakeClassifier]);

  // Video Upload Handler
  const handleFileUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      const url = URL.createObjectURL(file);
      setUploadedVideoUrl(url);
      if (videoRef.current) {
        videoRef.current.src = url;
        videoRef.current.play();
        setIsPlaying(true);
      }
    }
  };

  return (
    <div className="min-h-screen p-4 sm:p-6 lg:p-8 flex flex-col items-center max-w-7xl mx-auto">
      {/* Top Navbar Header */}
      <Header
        activeMode={activeMode}
        setActiveMode={(m) => {
          setActiveMode(m);
          if (m === 'sample' && videoRef.current) {
            videoRef.current.src = selectedSampleVideo.file;
            videoRef.current.play();
            setIsPlaying(true);
          }
        }}
        audioEnabled={audioEnabled}
        setAudioEnabled={setAudioEnabled}
        fps={fps}
        latencyMs={latencyMs}
        confidence={confidence}
        isModelReady={isModelReady}
      />

      {/* Main Content Grid */}
      <div className="w-full grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Video Player & Skeleton Overlay Canvas */}
        <div className="lg:col-span-7 flex flex-col gap-4">
          <div className="glass-panel p-3 relative overflow-hidden flex flex-col items-center justify-center bg-black/60 rounded-2xl border border-slate-800 shadow-2xl">
            <div className="relative w-full aspect-[4/3] rounded-xl overflow-hidden bg-slate-950 flex items-center justify-center">
              {/* Video Element */}
              <video
                ref={videoRef}
                src={activeMode === 'sample' ? selectedSampleVideo.file : activeMode === 'upload' ? uploadedVideoUrl : undefined}
                autoPlay
                playsInline
                muted
                loop={activeMode === 'sample'}
                playbackRate={playbackRate}
                className="w-full h-full object-contain"
                onPlay={() => setIsPlaying(true)}
                onPause={() => setIsPlaying(false)}
              />

              {/* Skeleton Canvas Overlay */}
              <SkeletonCanvas
                width={videoDimensions.width}
                height={videoDimensions.height}
                keypoints={keypoints}
                confidence={confidence}
                jointStatuses={jointStatuses}
                isCorrect={isCorrect}
                detected={detected}
              />

              {/* Top Video HUD Badges */}
              <div className="absolute top-3 left-3 flex items-center gap-2 z-30">
                <div className="glass-pill bg-black/60 text-white border-white/10 text-[11px]">
                  <span className={`w-2 h-2 rounded-full ${detected ? 'bg-emerald-400 animate-pulse' : 'bg-rose-400'}`} />
                  {detected ? `Tracking 17 Keypoints (${Math.round(confidence * 100)}%)` : 'Searching for Person...'}
                </div>
                {isAutoMode && detectedPose && (
                  <div className="glass-pill bg-indigo-950/70 text-indigo-300 border-indigo-500/30 text-[11px]">
                    ✨ Auto: {detectedPose}
                  </div>
                )}
              </div>

              {/* Pose Match HUD Overlay */}
              <div className="absolute bottom-3 right-3 z-30">
                <div
                  className={`px-3 py-1.5 rounded-xl backdrop-blur-md border text-xs font-bold flex items-center gap-2 shadow-lg ${
                    isCorrect
                      ? 'bg-emerald-500/30 text-emerald-200 border-emerald-400/50'
                      : 'bg-rose-500/30 text-rose-200 border-rose-400/50'
                  }`}
                >
                  <span>{isCorrect ? '✅ POSE MATCHED' : '⚠️ ADJUST ALIGNMENT'}</span>
                  <span className="font-mono">{score}%</span>
                </div>
              </div>
            </div>

            {/* Video Mode Specific Controls */}
            {activeMode === 'sample' && (
              <DemoVideoControls
                selectedVideo={selectedSampleVideo}
                onSelectVideo={(v) => {
                  setSelectedSampleVideo(v);
                  setSelectedPose(v.pose);
                  if (videoRef.current) {
                    videoRef.current.src = v.file;
                    videoRef.current.play();
                    setIsPlaying(true);
                  }
                }}
                isPlaying={isPlaying}
                onTogglePlay={() => {
                  if (videoRef.current) {
                    if (isPlaying) videoRef.current.pause();
                    else videoRef.current.play();
                  }
                }}
                playbackRate={playbackRate}
                onChangePlaybackRate={(rate) => {
                  setPlaybackRate(rate);
                  if (videoRef.current) videoRef.current.playbackRate = rate;
                }}
              />
            )}

            {activeMode === 'upload' && (
              <div className="w-full glass-panel p-4 mt-4 flex items-center justify-between">
                <div>
                  <h4 className="text-xs font-bold text-white">Upload Custom Yoga Video</h4>
                  <p className="text-[11px] text-slate-400">Select any MP4, WebM, or MOV yoga recording from your device.</p>
                </div>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="video/*"
                  onChange={handleFileUpload}
                  className="text-xs text-slate-400 file:mr-3 file:py-1.5 file:px-3 file:rounded-xl file:border-0 file:text-xs file:font-semibold file:bg-sky-500 file:text-white hover:file:bg-sky-600 cursor-pointer"
                />
              </div>
            )}
          </div>

          {/* Pose Selector Grid */}
          <PoseSelector
            selectedPose={selectedPose}
            onSelectPose={(p) => setSelectedPose(p)}
            detectedPose={detectedPose}
            isAutoMode={isAutoMode}
            setIsAutoMode={setIsAutoMode}
          />
        </div>

        {/* Right Column: Posture Assessment & Feedback Dashboard */}
        <div className="lg:col-span-5 flex flex-col gap-4">
          <FeedbackPanel
            score={score}
            isCorrect={isCorrect}
            detectedPose={detectedPose}
            targetPose={selectedPose}
            mistakeType={mistakeType}
            faults={faults}
            jointStatuses={jointStatuses}
            rules={rules}
          />
        </div>
      </div>
    </div>
  );
}
