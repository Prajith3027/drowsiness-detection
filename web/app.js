import {
  FaceLandmarker,
  FilesetResolver,
  DrawingUtils
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

// ==========================================================================
// Landmark Indices (Identical to Python Reference)
// ==========================================================================
// Right eye indices (P1, P2, P3, P4, P5, P6)
const RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144];
// Left eye indices (P1, P2, P3, P4, P5, P6)
const LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380];

// ==========================================================================
// Application State & Telemetry
// ==========================================================================
let faceLandmarker = null;
let videoElement = null;
let canvasElement = null;
let canvasCtx = null;
let chartCanvas = null;
let chartCtx = null;

let isCameraRunning = false;
let isModelLoaded = false;
let animationFrameId = null;

// Drowsiness Detection Parameters
let earThreshold = 0.21;
let closedDurationThreshold = 2.0; // in seconds
let isSoundEnabled = true;
let isMirrorMode = true;
let showLandmarks = true;

// State Machine Timers
let eyesClosedStartTime = 0;
let isCurrentlyDrowsy = false;
let previousEyesClosed = false;
let noFaceStartTime = 0;

// Temporal Smoothing for Robustness Against Jitter & Lighting
const EAR_SMOOTHING_WINDOW = 3;
const recentEarValues = [];

// Telemetry Stats
let blinkCount = 0;
let drowsyEventCount = 0;
let sessionStartTime = null;
let sessionTimerInterval = null;

// Performance Benchmarking
let frameCount = 0;
let currentFps = 0;
let lastFpsUpdateTime = performance.now();

// Rolling Waveform History
const EAR_HISTORY_LENGTH = 60;
const earHistory = new Array(EAR_HISTORY_LENGTH).fill(0.3);

// ==========================================================================
// Web Audio API Synthesizer (2500 Hz Alarm Pulse Tone)
// ==========================================================================
let audioCtx = null;
let isAlarmPlaying = false;
let alarmPulseInterval = null;

function initAudioContext() {
  if (!audioCtx) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (AudioContextClass) {
      audioCtx = new AudioContextClass();
    }
  }
  if (audioCtx && audioCtx.state === "suspended") {
    audioCtx.resume();
  }
}

function startAlarmAudio() {
  if (!isSoundEnabled || isAlarmPlaying) return;
  initAudioContext();
  if (!audioCtx) return;

  try {
    isAlarmPlaying = true;
    updateAlarmUI(true);

    const pulseTone = () => {
      if (!isAlarmPlaying || !isSoundEnabled) return;

      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();

      osc.type = "sine";
      osc.frequency.setValueAtTime(2500, audioCtx.currentTime);

      gain.gain.setValueAtTime(0.01, audioCtx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.4, audioCtx.currentTime + 0.05);
      gain.gain.setValueAtTime(0.4, audioCtx.currentTime + 0.35);
      gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.45);

      osc.connect(gain);
      gain.connect(audioCtx.destination);

      osc.start();
      osc.stop(audioCtx.currentTime + 0.48);
    };

    pulseTone();
    alarmPulseInterval = setInterval(pulseTone, 500);
  } catch (err) {
    console.warn("Audio alert error:", err);
  }
}

function stopAlarmAudio() {
  isAlarmPlaying = false;
  if (alarmPulseInterval) {
    clearInterval(alarmPulseInterval);
    alarmPulseInterval = null;
  }
  updateAlarmUI(false);
}

function updateAlarmUI(isPlaying) {
  const bullet = document.getElementById("alarm-status-indicator");
  const statusAudioAlert = document.getElementById("status-audio-alert");
  const dotAudioAlert = document.getElementById("dot-audio-alert");

  if (!isSoundEnabled) {
    if (bullet) bullet.innerHTML = '<span class="status-bullet muted"></span><span id="alarm-status-text">Muted</span>';
    if (statusAudioAlert) {
      statusAudioAlert.textContent = "Muted";
      statusAudioAlert.className = "pipeline-status";
    }
    if (dotAudioAlert) dotAudioAlert.className = "pipeline-dot";
  } else if (isPlaying) {
    if (bullet) bullet.innerHTML = '<span class="status-bullet active-alarm"></span><span id="alarm-status-text" style="color:#f87171">ALERTING!</span>';
    if (statusAudioAlert) {
      statusAudioAlert.textContent = "ALERTING!";
      statusAudioAlert.className = "pipeline-status active";
    }
    if (dotAudioAlert) dotAudioAlert.className = "pipeline-dot alert";
  } else {
    if (bullet) bullet.innerHTML = '<span class="status-bullet ready"></span><span id="alarm-status-text">Ready</span>';
    if (statusAudioAlert) {
      statusAudioAlert.textContent = "Ready";
      statusAudioAlert.className = "pipeline-status ready";
    }
    if (dotAudioAlert) dotAudioAlert.className = "pipeline-dot active";
  }
}

// ==========================================================================
// DOM Element Registry
// ==========================================================================
const elements = {
  systemStatusIndicator: document.getElementById("system-status-indicator"),
  systemStatusText: document.getElementById("system-status-text"),
  alarmBanner: document.getElementById("drowsiness-alarm-banner"),
  video: document.getElementById("webcam-video"),
  canvas: document.getElementById("output-canvas"),
  cameraPlaceholder: document.getElementById("camera-placeholder"),
  modelLoader: document.getElementById("model-loader"),
  loaderStatus: document.getElementById("loader-status"),
  emergencyOverlay: document.getElementById("emergency-overlay"),

  btnStartCamera: document.getElementById("btn-start-camera"),
  btnStopCamera: document.getElementById("btn-stop-camera"),
  btnPlaceholderStart: document.getElementById("btn-placeholder-start"),
  btnToggleSound: document.getElementById("btn-toggle-sound"),
  soundBtnText: document.getElementById("sound-btn-text"),
  btnTestAlarm: document.getElementById("btn-test-alarm"),

  errorBox: document.getElementById("error-message-box"),
  errorText: document.getElementById("error-text"),

  fpsBadge: document.getElementById("fps-badge"),
  resolutionBadge: document.getElementById("resolution-badge"),

  driverStateBadge: document.getElementById("driver-state-badge"),
  driverStateDetail: document.getElementById("driver-state-detail"),
  closureDuration: document.getElementById("closure-duration"),
  closureProgress: document.getElementById("closure-progress"),
  alarmThresholdLabel: document.getElementById("alarm-threshold-label"),

  avgEarVal: document.getElementById("avg-ear-val"),
  leftEarVal: document.getElementById("left-ear-val"),
  rightEarVal: document.getElementById("right-ear-val"),
  earThresholdVal: document.getElementById("ear-threshold-val"),

  blinkCount: document.getElementById("blink-count"),
  drowsyCount: document.getElementById("drowsy-count"),
  sessionTime: document.getElementById("session-time"),

  // Pipeline Status Elements
  dotFaceDetection: document.getElementById("dot-face-detection"),
  statusFaceDetection: document.getElementById("status-face-detection"),
  dotEyeTracking: document.getElementById("dot-eye-tracking"),
  statusEyeTracking: document.getElementById("status-eye-tracking"),
  dotDrowsinessMonitoring: document.getElementById("dot-drowsiness-monitoring"),
  statusDrowsinessMonitoring: document.getElementById("status-drowsiness-monitoring"),
  attentionStatusText: document.getElementById("attention-status-text"),

  // Controls & Tuning
  inputEarThreshold: document.getElementById("input-ear-threshold"),
  labelEarThreshold: document.getElementById("label-ear-threshold"),
  inputAlarmDuration: document.getElementById("input-alarm-duration"),
  labelAlarmDuration: document.getElementById("label-alarm-duration"),
  toggleLandmarks: document.getElementById("toggle-landmarks"),
  toggleMirror: document.getElementById("toggle-mirror")
};

// ==========================================================================
// MediaPipe Initialization (Tracks up to 2 faces & prioritizes primary driver)
// ==========================================================================
async function initMediaPipe() {
  try {
    elements.modelLoader.classList.remove("hidden");
    elements.loaderStatus.textContent = "Loading MediaPipe Tasks Vision WASM...";

    const filesetResolver = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    elements.loaderStatus.textContent = "Loading Face Landmarker Neural Network...";

    faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
      baseOptions: {
        modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate: "GPU"
      },
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
      runningMode: "VIDEO",
      numFaces: 2 // Detect multiple faces and lock onto the largest (closest driver)
    });

    isModelLoaded = true;
    elements.modelLoader.classList.add("hidden");
    elements.systemStatusIndicator.classList.add("active");
    elements.systemStatusText.textContent = "AI Model Ready";
    console.log("MediaPipe FaceLandmarker successfully initialized.");
  } catch (err) {
    console.error("Failed to load MediaPipe model:", err);
    elements.loaderStatus.textContent = "Failed to load model. Check network connection.";
    showError("Could not load MediaPipe AI model. Please check network connection and reload.");
  }
}

// ==========================================================================
// Computer Vision Math & EAR Calculations
// ==========================================================================
function euclideanDist(p1, p2) {
  const dx = p1.x - p2.x;
  const dy = p1.y - p2.y;
  return Math.sqrt(dx * dx + dy * dy);
}

function calculateEAR(landmarks, eyeIndices, width, height) {
  const pts = eyeIndices.map(idx => ({
    x: landmarks[idx].x * width,
    y: landmarks[idx].y * height
  }));

  // Vertical distances (numerator)
  const v1 = euclideanDist(pts[1], pts[5]);
  const v2 = euclideanDist(pts[2], pts[4]);

  // Horizontal distance (denominator)
  const h = euclideanDist(pts[0], pts[3]);

  if (h === 0 || isNaN(h)) return { ear: 0.0, pts };

  // EAR Formula: (v1 + v2) / (2.0 * h)
  const ear = (v1 + v2) / (2.0 * h);
  return { ear: isNaN(ear) ? 0.0 : ear, pts };
}

function getBoundingBox(pts) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of pts) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  return { minX, minY, maxX, maxY };
}

// Selects the closest primary face (largest area) if multiple passengers appear
function selectPrimaryDriverFace(faceLandmarksList, width, height) {
  if (!faceLandmarksList || faceLandmarksList.length === 0) return null;
  if (faceLandmarksList.length === 1) return faceLandmarksList[0];

  let largestArea = -1;
  let primaryFace = faceLandmarksList[0];

  for (const landmarks of faceLandmarksList) {
    const allXs = landmarks.map(lm => lm.x * width);
    const allYs = landmarks.map(lm => lm.y * height);
    const w = Math.max(...allXs) - Math.min(...allXs);
    const h = Math.max(...allYs) - Math.min(...allYs);
    const area = w * h;
    if (area > largestArea) {
      largestArea = area;
      primaryFace = landmarks;
    }
  }
  return primaryFace;
}

// ==========================================================================
// Webcam Stream Lifecycle with Overconstrained Fallback
// ==========================================================================
async function startCamera() {
  initAudioContext();
  hideError();

  if (!isModelLoaded) {
    await initMediaPipe();
    if (!isModelLoaded) return;
  }

  let stream = null;

  // Try ideal high resolution first
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: "user"
      },
      audio: false
    });
  } catch (err) {
    console.warn("Retrying with generic video constraints due to:", err);
    try {
      // Fallback for older or mobile cameras
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    } catch (fallbackErr) {
      console.error("Camera access error:", fallbackErr);
      let msg = "Could not access webcam. Please ensure camera permission is granted.";
      if (fallbackErr.name === "NotAllowedError" || fallbackErr.name === "PermissionDeniedError") {
        msg = "Camera permission was denied. Please allow camera access in your browser settings.";
      } else if (fallbackErr.name === "NotFoundError" || fallbackErr.name === "DevicesNotFoundError") {
        msg = "No webcam device detected on your system.";
      } else if (fallbackErr.name === "NotReadableError" || fallbackErr.name === "TrackStartError") {
        msg = "Webcam is already in use by another application.";
      }
      showError(msg);
      return;
    }
  }

  elements.video.srcObject = stream;
  await elements.video.play();

  isCameraRunning = true;
  elements.cameraPlaceholder.classList.add("hidden");

  // Update Buttons
  elements.btnStartCamera.disabled = true;
  elements.btnStopCamera.disabled = false;

  elements.systemStatusText.textContent = "Monitoring Active";

  // Setup Canvas
  canvasElement.width = elements.video.videoWidth || 1280;
  canvasElement.height = elements.video.videoHeight || 720;
  elements.resolutionBadge.textContent = `${canvasElement.width} x ${canvasElement.height}`;

  setPipelineActive(true, true);
  startSessionTimer();
  requestAnimationFrame(renderLoop);
}

function stopCamera() {
  if (animationFrameId) {
    cancelAnimationFrame(animationFrameId);
    animationFrameId = null;
  }

  if (elements.video.srcObject) {
    const tracks = elements.video.srcObject.getTracks();
    tracks.forEach(track => track.stop());
    elements.video.srcObject = null;
  }

  isCameraRunning = false;
  stopAlarmAudio();
  resetDrowsinessState();
  stopSessionTimer();

  // Reset Buttons
  elements.btnStartCamera.disabled = false;
  elements.btnStopCamera.disabled = true;

  elements.cameraPlaceholder.classList.remove("hidden");
  elements.systemStatusText.textContent = "System Idle";
  elements.driverStateBadge.className = "state-banner state-idle";
  elements.driverStateBadge.textContent = "INACTIVE";
  elements.driverStateDetail.textContent = "Camera offline. Start camera to begin.";
  elements.fpsBadge.textContent = "FPS: 0";

  setPipelineActive(false, false);
}

function setPipelineActive(isRunning, hasFace) {
  if (isRunning) {
    if (hasFace) {
      elements.dotFaceDetection.className = "pipeline-dot active";
      elements.statusFaceDetection.textContent = "Active";
      elements.statusFaceDetection.className = "pipeline-status active";

      elements.dotEyeTracking.className = "pipeline-dot active";
      elements.statusEyeTracking.textContent = "Active";
      elements.statusEyeTracking.className = "pipeline-status active";
    } else {
      elements.dotFaceDetection.className = "pipeline-dot alert";
      elements.statusFaceDetection.textContent = "Searching...";
      elements.statusFaceDetection.className = "pipeline-status";

      elements.dotEyeTracking.className = "pipeline-dot";
      elements.statusEyeTracking.textContent = "Lost";
      elements.statusEyeTracking.className = "pipeline-status";
    }

    elements.dotDrowsinessMonitoring.className = "pipeline-dot active";
    elements.statusDrowsinessMonitoring.textContent = "Active";
    elements.statusDrowsinessMonitoring.className = "pipeline-status active";
    elements.attentionStatusText.textContent = hasFace ? "Driver Focused" : "Distraction Alert";
  } else {
    elements.dotFaceDetection.className = "pipeline-dot";
    elements.statusFaceDetection.textContent = "Standby";
    elements.statusFaceDetection.className = "pipeline-status";

    elements.dotEyeTracking.className = "pipeline-dot";
    elements.statusEyeTracking.textContent = "Standby";
    elements.statusEyeTracking.className = "pipeline-status";

    elements.dotDrowsinessMonitoring.className = "pipeline-dot";
    elements.statusDrowsinessMonitoring.textContent = "Standby";
    elements.statusDrowsinessMonitoring.className = "pipeline-status";

    elements.attentionStatusText.textContent = "Standby";
  }
}

// ==========================================================================
// Drowsiness State Machine (EAR & Absence Tracking)
// ==========================================================================
function updateDrowsinessState(eyesClosed, avgEar, faceDetected) {
  const currentTime = performance.now() / 1000.0;

  if (eyesClosed) {
    if (eyesClosedStartTime === 0) {
      eyesClosedStartTime = currentTime;
    }

    const elapsedClosed = currentTime - eyesClosedStartTime;
    elements.closureDuration.textContent = `${elapsedClosed.toFixed(2)} s`;

    const progressPercent = Math.min(100, (elapsedClosed / closedDurationThreshold) * 100);
    elements.closureProgress.style.width = `${progressPercent}%`;

    if (elapsedClosed >= closedDurationThreshold) {
      // 3. DROWSY: Strong Red Warning Indication
      if (!isCurrentlyDrowsy) {
        isCurrentlyDrowsy = true;
        drowsyEventCount++;
        elements.drowsyCount.textContent = drowsyEventCount;
      }

      elements.driverStateBadge.className = "state-banner state-drowsy";
      elements.driverStateBadge.textContent = "DROWSY";
      elements.driverStateDetail.textContent = faceDetected
        ? `Continuous closure: ${elapsedClosed.toFixed(1)}s (Threshold: ${closedDurationThreshold}s)`
        : `No face detected / Driver distracted for ${elapsedClosed.toFixed(1)}s`;

      elements.alarmBanner.classList.remove("hidden");
      elements.emergencyOverlay.classList.remove("hidden");
      startAlarmAudio();
    } else {
      // 2. EYES CLOSED: Warning Indication (Amber)
      elements.driverStateBadge.className = "state-banner state-closed";
      elements.driverStateBadge.textContent = faceDetected ? "EYES CLOSED" : "LOOKING AWAY";
      elements.driverStateDetail.textContent = faceDetected
        ? `Closure duration: ${elapsedClosed.toFixed(1)}s (Alarm in: ${(closedDurationThreshold - elapsedClosed).toFixed(1)}s)`
        : `Face not tracked (${elapsedClosed.toFixed(1)}s)`;

      elements.alarmBanner.classList.add("hidden");
      elements.emergencyOverlay.classList.add("hidden");
      stopAlarmAudio();
    }
  } else {
    // 1. AWAKE: Green Visual Indication
    if (previousEyesClosed && eyesClosedStartTime > 0) {
      const closedDuration = currentTime - eyesClosedStartTime;
      if (closedDuration >= 0.08 && closedDuration < closedDurationThreshold) {
        blinkCount++;
        elements.blinkCount.textContent = blinkCount;
      }
    }

    eyesClosedStartTime = 0;
    isCurrentlyDrowsy = false;
    stopAlarmAudio();

    elements.closureDuration.textContent = "0.00 s";
    elements.closureProgress.style.width = "0%";

    elements.driverStateBadge.className = "state-banner state-awake";
    elements.driverStateBadge.textContent = "AWAKE";
    elements.driverStateDetail.textContent = `Driver alert and attentive (EAR: ${avgEar.toFixed(2)})`;

    elements.alarmBanner.classList.add("hidden");
    elements.emergencyOverlay.classList.add("hidden");
  }

  previousEyesClosed = eyesClosed;
}

function resetDrowsinessState() {
  eyesClosedStartTime = 0;
  isCurrentlyDrowsy = false;
  previousEyesClosed = false;
  elements.closureDuration.textContent = "0.00 s";
  elements.closureProgress.style.width = "0%";
  elements.alarmBanner.classList.add("hidden");
  elements.emergencyOverlay.classList.add("hidden");
  elements.avgEarVal.textContent = "0.00";
  elements.leftEarVal.textContent = "0.00";
  elements.rightEarVal.textContent = "0.00";
}

// ==========================================================================
// Main Vision Loop
// ==========================================================================
async function renderLoop() {
  if (!isCameraRunning) return;

  const now = performance.now();
  frameCount++;
  if (now - lastFpsUpdateTime >= 1000) {
    currentFps = Math.round((frameCount * 1000) / (now - lastFpsUpdateTime));
    elements.fpsBadge.textContent = `FPS: ${currentFps}`;
    frameCount = 0;
    lastFpsUpdateTime = now;
  }

  const width = canvasElement.width;
  const height = canvasElement.height;

  // Draw current frame to canvas
  canvasCtx.save();
  if (isMirrorMode) {
    canvasCtx.translate(width, 0);
    canvasCtx.scale(-1, 1);
  }
  canvasCtx.drawImage(elements.video, 0, 0, width, height);
  canvasCtx.restore();

  let eyesClosed = false;
  let avgEar = 0;
  let leftEar = 0;
  let rightEar = 0;
  let faceDetected = false;

  try {
    const detectionResult = faceLandmarker.detectForVideo(elements.video, now);
    const primaryFace = selectPrimaryDriverFace(detectionResult.faceLandmarks, width, height);

    if (primaryFace) {
      faceDetected = true;
      noFaceStartTime = 0;
      setPipelineActive(true, true);

      // Calculate EAR for both eyes
      const leftResult = calculateEAR(primaryFace, LEFT_EYE_INDICES, width, height);
      const rightResult = calculateEAR(primaryFace, RIGHT_EYE_INDICES, width, height);

      leftEar = leftResult.ear;
      rightEar = rightResult.ear;
      const rawAvgEar = (leftEar + rightEar) / 2.0;

      // Temporal smoothing (3-frame moving average to reject sensor/lighting glitches)
      recentEarValues.push(rawAvgEar);
      if (recentEarValues.length > EAR_SMOOTHING_WINDOW) recentEarValues.shift();
      avgEar = recentEarValues.reduce((a, b) => a + b, 0) / recentEarValues.length;

      eyesClosed = avgEar < earThreshold;

      elements.avgEarVal.textContent = avgEar.toFixed(2);
      elements.leftEarVal.textContent = leftEar.toFixed(2);
      elements.rightEarVal.textContent = rightEar.toFixed(2);

      if (showLandmarks) {
        drawHUDOverlays(primaryFace, leftResult.pts, rightResult.pts, width, height, avgEar, eyesClosed);
      }
    } else {
      faceDetected = false;
      setPipelineActive(true, false);

      // Grace period for 1-frame tracking jitter before flagging closed
      const currTime = performance.now() / 1000.0;
      if (noFaceStartTime === 0) noFaceStartTime = currTime;

      if (currTime - noFaceStartTime > 0.25) {
        eyesClosed = true; // Driver looked away or slumped out of frame
      }

      elements.avgEarVal.textContent = "0.00";
      elements.leftEarVal.textContent = "0.00";
      elements.rightEarVal.textContent = "0.00";
    }
  } catch (err) {
    console.error("Frame processing error:", err);
  }

  updateDrowsinessState(eyesClosed, avgEar, faceDetected);

  // Update Waveform
  earHistory.push(avgEar);
  if (earHistory.length > EAR_HISTORY_LENGTH) {
    earHistory.shift();
  }
  drawEARChart();

  animationFrameId = requestAnimationFrame(renderLoop);
}

// ==========================================================================
// HUD Overlays & Waveform Drawing
// ==========================================================================
function drawHUDOverlays(landmarks, leftPts, rightPts, width, height, avgEar, eyesClosed) {
  canvasCtx.save();
  const mapX = (x) => isMirrorMode ? width - x : x;

  // Face Box
  const allXs = landmarks.map(lm => lm.x * width);
  const allYs = landmarks.map(lm => lm.y * height);
  const faceMinX = Math.max(0, Math.min(...allXs) - 20);
  const faceMinY = Math.max(0, Math.min(...allYs) - 20);
  const faceMaxX = Math.min(width, Math.max(...allXs) + 20);
  const faceMaxY = Math.min(height, Math.max(...allYs) + 20);

  const drawMinX = isMirrorMode ? width - faceMaxX : faceMinX;
  const drawFaceWidth = faceMaxX - faceMinX;

  canvasCtx.strokeStyle = eyesClosed ? "#f59e0b" : "#00f0ff";
  canvasCtx.lineWidth = 2;
  canvasCtx.strokeRect(drawMinX, faceMinY, drawFaceWidth, faceMaxY - faceMinY);

  // Corner Brackets
  const bracketLen = 22;
  canvasCtx.strokeStyle = eyesClosed ? "#ef4444" : "#10b981";
  canvasCtx.lineWidth = 3;
  // Top-left
  canvasCtx.beginPath();
  canvasCtx.moveTo(drawMinX, faceMinY + bracketLen);
  canvasCtx.lineTo(drawMinX, faceMinY);
  canvasCtx.lineTo(drawMinX + bracketLen, faceMinY);
  canvasCtx.stroke();
  // Top-right
  canvasCtx.beginPath();
  canvasCtx.moveTo(drawMinX + drawFaceWidth - bracketLen, faceMinY);
  canvasCtx.lineTo(drawMinX + drawFaceWidth, faceMinY);
  canvasCtx.lineTo(drawMinX + drawFaceWidth, faceMinY + bracketLen);
  canvasCtx.stroke();

  // Eye Bounding Boxes & Dots
  const drawEyeBox = (pts) => {
    const box = getBoundingBox(pts);
    const boxW = box.maxX - box.minX + 16;
    const boxH = box.maxY - box.minY + 16;
    const bMinX = isMirrorMode ? width - (box.maxX + 8) : box.minX - 8;
    const bMinY = box.minY - 8;

    canvasCtx.strokeStyle = eyesClosed ? "#ef4444" : "#10b981";
    canvasCtx.lineWidth = 1.5;
    canvasCtx.strokeRect(bMinX, bMinY, boxW, boxH);

    canvasCtx.fillStyle = eyesClosed ? "#f87171" : "#00f0ff";
    pts.forEach(p => {
      canvasCtx.beginPath();
      canvasCtx.arc(mapX(p.x), p.y, 2.5, 0, Math.PI * 2);
      canvasCtx.fill();
    });
  };

  drawEyeBox(leftPts);
  drawEyeBox(rightPts);

  // HUD Status Badge in Video
  canvasCtx.fillStyle = "rgba(9, 13, 22, 0.8)";
  canvasCtx.fillRect(20, 20, 240, 72);
  canvasCtx.strokeStyle = "rgba(255, 255, 255, 0.15)";
  canvasCtx.strokeRect(20, 20, 240, 72);

  canvasCtx.font = "bold 15px 'JetBrains Mono', monospace";
  canvasCtx.fillStyle = eyesClosed ? (isCurrentlyDrowsy ? "#ef4444" : "#f59e0b") : "#10b981";
  canvasCtx.fillText(`STATUS: ${eyesClosed ? (isCurrentlyDrowsy ? "DROWSY" : "EYES CLOSED") : "AWAKE"}`, 35, 48);

  canvasCtx.font = "13px 'Plus Jakarta Sans', sans-serif";
  canvasCtx.fillStyle = "#9ca3af";
  canvasCtx.fillText(`EAR: ${avgEar.toFixed(2)} (Threshold: ${earThreshold})`, 35, 72);

  canvasCtx.restore();
}

function drawEARChart() {
  if (!chartCtx) return;
  const w = chartCanvas.width;
  const h = chartCanvas.height;

  chartCtx.clearRect(0, 0, w, h);

  // Grid line
  chartCtx.strokeStyle = "rgba(255, 255, 255, 0.06)";
  chartCtx.lineWidth = 1;
  chartCtx.beginPath();
  chartCtx.moveTo(0, h / 2);
  chartCtx.lineTo(w, h / 2);
  chartCtx.stroke();

  // Threshold Line
  const thresholdY = h - (earThreshold / 0.4) * h;
  chartCtx.save();
  chartCtx.setLineDash([4, 4]);
  chartCtx.strokeStyle = "rgba(239, 68, 68, 0.8)";
  chartCtx.lineWidth = 1.5;
  chartCtx.beginPath();
  chartCtx.moveTo(0, thresholdY);
  chartCtx.lineTo(w, thresholdY);
  chartCtx.stroke();
  chartCtx.restore();

  // Plot Curve
  chartCtx.strokeStyle = "#00f0ff";
  chartCtx.lineWidth = 2;
  chartCtx.beginPath();

  const step = w / (EAR_HISTORY_LENGTH - 1);
  earHistory.forEach((val, i) => {
    const normalizedY = h - Math.min(1, Math.max(0, val / 0.4)) * h;
    if (i === 0) {
      chartCtx.moveTo(0, normalizedY);
    } else {
      chartCtx.lineTo(i * step, normalizedY);
    }
  });
  chartCtx.stroke();

  chartCtx.lineTo(w, h);
  chartCtx.lineTo(0, h);
  chartCtx.closePath();
  const gradient = chartCtx.createLinearGradient(0, 0, 0, h);
  gradient.addColorStop(0, "rgba(0, 240, 255, 0.2)");
  gradient.addColorStop(1, "rgba(0, 240, 255, 0.0)");
  chartCtx.fillStyle = gradient;
  chartCtx.fill();
}

// ==========================================================================
// Session Timer & Notifications
// ==========================================================================
function startSessionTimer() {
  sessionStartTime = performance.now();
  if (sessionTimerInterval) clearInterval(sessionTimerInterval);

  sessionTimerInterval = setInterval(() => {
    if (!sessionStartTime) return;
    const elapsedSeconds = Math.floor((performance.now() - sessionStartTime) / 1000);
    const mins = Math.floor(elapsedSeconds / 60).toString().padStart(2, "0");
    const secs = (elapsedSeconds % 60).toString().padStart(2, "0");
    elements.sessionTime.textContent = `${mins}:${secs}`;
  }, 1000);
}

function stopSessionTimer() {
  if (sessionTimerInterval) {
    clearInterval(sessionTimerInterval);
    sessionTimerInterval = null;
  }
}

function showError(message) {
  elements.errorText.textContent = message;
  elements.errorBox.classList.remove("hidden");
}

function hideError() {
  elements.errorBox.classList.add("hidden");
}

// ==========================================================================
// Event Listeners & Global Gestures
// ==========================================================================
function setupEventListeners() {
  // Global gesture unlock for Web Audio API
  document.addEventListener("click", () => {
    initAudioContext();
  }, { once: true });

  elements.btnStartCamera.addEventListener("click", startCamera);
  elements.btnStopCamera.addEventListener("click", stopCamera);
  elements.btnPlaceholderStart.addEventListener("click", startCamera);

  elements.btnToggleSound.addEventListener("click", () => {
    isSoundEnabled = !isSoundEnabled;
    elements.soundBtnText.textContent = `Audio Alarm: ${isSoundEnabled ? "ON" : "OFF"}`;
    elements.btnToggleSound.classList.toggle("btn-secondary", isSoundEnabled);
    elements.btnToggleSound.classList.toggle("btn-outline", !isSoundEnabled);
    if (!isSoundEnabled) {
      stopAlarmAudio();
    }
    updateAlarmUI(isAlarmPlaying);
  });

  elements.btnTestAlarm.addEventListener("click", () => {
    initAudioContext();
    startAlarmAudio();
    setTimeout(() => {
      stopAlarmAudio();
    }, 1200);
  });

  elements.inputEarThreshold.addEventListener("input", (e) => {
    earThreshold = parseFloat(e.target.value);
    elements.labelEarThreshold.textContent = earThreshold.toFixed(2);
    elements.earThresholdVal.textContent = earThreshold.toFixed(2);
  });

  elements.inputAlarmDuration.addEventListener("input", (e) => {
    closedDurationThreshold = parseFloat(e.target.value);
    elements.labelAlarmDuration.textContent = `${closedDurationThreshold.toFixed(1)}s`;
    elements.alarmThresholdLabel.textContent = `Drowsy Alarm Threshold: ${closedDurationThreshold.toFixed(1)}s`;
  });

  elements.toggleLandmarks.addEventListener("change", (e) => {
    showLandmarks = e.target.checked;
  });

  elements.toggleMirror.addEventListener("change", (e) => {
    isMirrorMode = e.target.checked;
  });

  videoElement = elements.video;
  canvasElement = elements.canvas;
  canvasCtx = canvasElement.getContext("2d");

  chartCanvas = document.getElementById("ear-chart");
  chartCtx = chartCanvas.getContext("2d");
}

document.addEventListener("DOMContentLoaded", () => {
  setupEventListeners();
  initMediaPipe();
});
