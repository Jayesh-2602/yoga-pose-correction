/**
 * ONNX Runtime Web Pipeline for YOLO26-Pose (yolo26n-pose.onnx)
 * 100% Client-Side In-Browser Inference.
 */

import * as ort from 'onnxruntime-web';

// Configure ONNX Runtime WebAssembly environment safely
if (typeof window !== 'undefined') {
  // If SharedArrayBuffer is not supported by the browser context, fall back to 1 thread
  const hasSharedArrayBuffer = typeof SharedArrayBuffer !== 'undefined';
  ort.env.wasm.numThreads = hasSharedArrayBuffer ? 2 : 1;
  ort.env.wasm.simd = true;
  // Point to public wasm location
  ort.env.wasm.wasmPaths = '/';
}

let session = null;
let isInitializing = false;
let preprocessCanvas = null;
let preprocessCtx = null;

const INPUT_SIZE = 256;
const CONF_THRESHOLD = 0.15; // Robust detection threshold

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
    console.log('[YOLO26-Pose] Model initialized successfully! Input:', session.inputNames, 'Output:', session.outputNames);
  } catch (err) {
    console.error('[YOLO26-Pose] ONNX Session Init Error:', err);
    throw err;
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
    const outputTensor = results[session.outputNames[0]]; // Shape: [1, 300, 57]

    const latencyMs = Math.round(performance.now() - startTime);
    const parsed = parseYoloOutput(outputTensor, destWidth, destHeight);

    return {
      keypoints: parsed.keypoints,
      confidence: parsed.confidence,
      box: parsed.box,
      latencyMs,
      detected: parsed.detected
    };
  } catch (err) {
    console.error('[YOLO26-Pose] Detection error:', err);
    return null;
  }
}

/**
 * Parses YOLO26-Pose output tensor format [1, 300, 57].
 */
function parseYoloOutput(outputTensor, destWidth, destHeight) {
  const data = outputTensor.data;
  const dims = outputTensor.dims; // e.g. [1, 300, 57]
  
  let bestConf = -1;
  let bestKpts = null;
  let bestBox = null;

  if (dims.length === 3 && dims[1] === 300 && dims[2] >= 57) {
    const numDetections = dims[1];
    const featDim = dims[2];

    const scaleX = destWidth / INPUT_SIZE;
    const scaleY = destHeight / INPUT_SIZE;

    for (let d = 0; d < numDetections; d++) {
      const offset = d * featDim;
      const score = data[offset + 4]; // Box score or person confidence

      if (score >= CONF_THRESHOLD && score > bestConf) {
        bestConf = score;
        const x1 = data[offset];
        const y1 = data[offset + 1];
        const x2 = data[offset + 2];
        const y2 = data[offset + 3];

        bestBox = [
          x1 * scaleX,
          y1 * scaleY,
          (x2 - x1) * scaleX,
          (y2 - y1) * scaleY
        ];

        const kpts = [];
        // 17 keypoints starting at index 6 (each has 3 values: x, y, conf)
        const kpOffset = offset + 6;
        for (let k = 0; k < 17; k++) {
          const kx = data[kpOffset + k * 3] * scaleX;
          const ky = data[kpOffset + k * 3 + 1] * scaleY;
          const kc = data[kpOffset + k * 3 + 2];
          kpts.push([kx, ky, kc]);
        }
        bestKpts = kpts;
      }
    }
  }

  if (!bestKpts) {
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
    detected: meanConf >= 0.15
  };
}
