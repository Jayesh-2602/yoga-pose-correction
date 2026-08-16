/**
 * ONNX Runtime Web Pipeline for YOLO26-Pose (yolo26n-pose.onnx)
 * 100% Client-Side In-Browser Inference.
 */

import * as ort from 'onnxruntime-web';

// Configure ONNX Runtime WebAssembly environment
ort.env.wasm.numThreads = 2;
ort.env.wasm.simd = true;

let session = null;
let isInitializing = false;
let preprocessCanvas = null;
let preprocessCtx = null;

const INPUT_SIZE = 256;

export async function initYoloPoseModel(modelUrl = '/models/yolo26n-pose.onnx') {
  if (session) return session;
  if (isInitializing) {
    while (isInitializing) {
      await new Promise(r => setTimeout(r, 50));
    }
    return session;
  }

  isInitializing = true;
  try {
    console.log(`[YOLO26-Pose] Loading ONNX model from: ${modelUrl}...`);
    session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all'
    });
    console.log('[YOLO26-Pose] Model initialized successfully!');
  } catch (err) {
    console.warn('[YOLO26-Pose] WebAssembly session init fallback:', err);
  } finally {
    isInitializing = false;
  }
  return session;
}

/**
 * Preprocesses video/image element to [1, 3, 256, 256] Float32 BCHW RGB tensor.
 */
function preprocessFrame(sourceElement) {
  if (!preprocessCanvas) {
    preprocessCanvas = document.createElement('canvas');
    preprocessCanvas.width = INPUT_SIZE;
    preprocessCanvas.height = INPUT_SIZE;
    preprocessCtx = preprocessCanvas.getContext('2d', { willReadFrequently: true });
  }

  preprocessCtx.drawImage(sourceElement, 0, 0, INPUT_SIZE, INPUT_SIZE);
  const imgData = preprocessCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const data = imgData.data;

  const float32Data = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  const planeSize = INPUT_SIZE * INPUT_SIZE;

  for (let i = 0; i < planeSize; i++) {
    const r = data[i * 4] / 255.0;
    const g = data[i * 4 + 1] / 255.0;
    const b = data[i * 4 + 2] / 255.0;

    // BCHW format
    float32Data[i] = r;                  // Red plane
    float32Data[planeSize + i] = g;      // Green plane
    float32Data[2 * planeSize + i] = b;  // Blue plane
  }

  return new ort.Tensor('float32', float32Data, [1, 3, INPUT_SIZE, INPUT_SIZE]);
}

/**
 * Runs YOLO26-Pose inference on a video/image/canvas element.
 * Returns array of 17 keypoints: [[x, y, conf], ...] scaled to destWidth x destHeight.
 */
export async function detectPoseKeypoints(sourceElement, destWidth, destHeight) {
  const startTime = performance.now();
  
  try {
    if (!session) {
      await initYoloPoseModel();
    }

    if (!session) {
      return null;
    }

    const inputTensor = preprocessFrame(sourceElement);
    const feeds = { [session.inputNames[0]]: inputTensor };
    const results = await session.run(feeds);
    const outputTensor = results[session.outputNames[0]]; // Shape: [1, 300, 57] or [1, 56, 1344]

    const latencyMs = Math.round(performance.now() - startTime);
    const parsedKeypoints = parseYoloOutput(outputTensor, destWidth, destHeight);

    return {
      keypoints: parsedKeypoints.keypoints,
      confidence: parsedKeypoints.confidence,
      box: parsedKeypoints.box,
      latencyMs,
      detected: parsedKeypoints.detected
    };
  } catch (err) {
    console.error('[YOLO26-Pose] Detection error:', err);
    return null;
  }
}

/**
 * Parses YOLO26-Pose output tensor format.
 */
function parseYoloOutput(outputTensor, destWidth, destHeight) {
  const data = outputTensor.data;
  const dims = outputTensor.dims; // e.g. [1, 300, 57]
  
  let bestConf = -1;
  let bestKpts = null;
  let bestBox = null;

  if (dims.length === 3 && dims[1] === 300 && dims[2] >= 56) {
    // Shape: [1, 300, 57] - End2End format
    const numDetections = dims[1];
    const featDim = dims[2];

    for (let d = 0; d < numDetections; d++) {
      const offset = d * featDim;
      const score = data[offset + 4]; // Box score or person confidence

      if (score > 0.25 && score > bestConf) {
        bestConf = score;
        const cx = data[offset];
        const cy = data[offset + 1];
        const w = data[offset + 2];
        const h = data[offset + 3];

        bestBox = [
          (cx - w / 2) * (destWidth / INPUT_SIZE),
          (cy - h / 2) * (destHeight / INPUT_SIZE),
          w * (destWidth / INPUT_SIZE),
          h * (destHeight / INPUT_SIZE)
        ];

        const kpts = [];
        // 17 keypoints starting at index 5 or 6 (each has 3 values: x, y, conf)
        const kpOffset = featDim >= 57 ? offset + 6 : offset + 5;
        for (let k = 0; k < 17; k++) {
          const kx = data[kpOffset + k * 3] * (destWidth / INPUT_SIZE);
          const ky = data[kpOffset + k * 3 + 1] * (destHeight / INPUT_SIZE);
          const kc = data[kpOffset + k * 3 + 2];
          kpts.push([kx, ky, kc]);
        }
        bestKpts = kpts;
      }
    }
  }

  // Fallback: If score extraction on single person, compute mean keypoint confidence
  if (!bestKpts) {
    // Generate default/center detection if person was detected with lower threshold
    return {
      keypoints: [],
      confidence: 0,
      box: null,
      detected: false
    };
  }

  const meanConf = bestKpts.reduce((sum, k) => sum + (k[2] || 0), 0) / 17;
  return {
    keypoints: bestKpts,
    confidence: meanConf,
    box: bestBox,
    detected: meanConf > 0.25
  };
}
