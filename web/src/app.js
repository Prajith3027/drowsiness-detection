import {
  FaceLandmarker,
  FilesetResolver,
  DrawingUtils
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

// ==========================================================================
// Configurable Parameters (Tuning & Thresholds)
// ==========================================================================
export const CONFIG = {
  EAR_THRESHOLD: 0.21,          // Threshold below which eyes are considered closed
  DROWSINESS_DURATION: 2.0,     // Continuous eye closure duration (seconds) to trigger DROWSY
  MAX_MISSING_FRAMES: 10,       // Max tolerated missing detection frames (~0.33s) before declaring face lost
  MIN_BLINK_DURATION: 0.06,     // Minimum duration (seconds) for a valid blink (noise rejection)
  MAX_BLINK_DURATION: 1.0,      // Maximum duration (seconds) for a normal blink (longer is drowsiness)
  BLINK_COOLDOWN: 0.15          // Debounce cooldown (seconds) after a blink to prevent bounce
};

// Landmark Indices (Identical to Python Reference)
const RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144];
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
let isSoundEnabled = true;
let isMirrorMode = true;
let showLandmarks = true;

// Blink State Variables (OPEN -> CLOSED -> OPEN)
let eyeState = "OPEN";               // "OPEN" or "CLOSED"
let eyeClosedStartTime = 0;          // Timestamp when eyes first transition from OPEN -> CLOSED
let lastBlinkEndTime = 0;            // Timestamp of the last verified blink completion
let blinkCount = 0;                  // Total verified blinks

// Drowsiness State & Duration Variables
let drowsinessClosedStartTime = 0;   // Timestamp of continuous bilateral closure
let isCurrentlyDrowsy = false;
let missingFramesCount = 0;          // Tolerated missing detection frames
let drowsinessAlertCount = 0;        // Total distinct drowsiness alert episodes
let totalDrowsyDuration = 0;         // Accumulated seconds spent in drowsy state
let currentDrowsyEpisodeStart = 0;   // Timestamp when active episode exceeded threshold

// Temporal Smoothing for Robustness Against Jitter & Lighting
const EAR_SMOOTHING_WINDOW = 3;
const recentEarValues = [];

// Session Performance Tracking
let sessionStartTime = null;
let sessionTimerInterval = null;
let sessionDurationSeconds = 0;
let frameCount = 0;
let currentFps = 0;
let lastFpsUpdateTime = performance.now();

// Detection Event History Log (Latest 10 events)
const MAX_HISTORY_EVENTS = 10;
const eventHistory = [];

// Rolling Waveform History
const EAR_HISTORY_LENGTH = 60;
const earHistory = new Array(EAR_HISTORY_LENGTH).fill(0.3);

// ==========================================================================
// MediaRecorder Video Recording State
// ==========================================================================
let mediaRecorder = null;
let recordedChunks = [];
let isRecording = false;
let recordingStartTime = null;
let recordingTimerInterval = null;

// ==========================================================================
// Web Audio API Synthesizer (2500 Hz Alarm Pulse Tone)
// ==========================================================================
let audioCtx = null;
let isAlarmPlaying = false;
let alarmPulseInterval = null;

function initAudioContext() {
  if (!audioCtx) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (AudioContextClass) audioCtx = new AudioContextClass();
  }
  if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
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

  if (!isSoundEnabled) {
    if (bullet) bullet.innerHTML = '<span class="status-bullet muted"></span><span id="alarm-status-text">MUTED</span>';
  } else if (isPlaying) {
    if (bullet) bullet.innerHTML = '<span class="status-bullet active-alarm"></span><span id="alarm-status-text" style="color:#f87171">ALERTING</span>';
  } else {
    if (bullet) bullet.innerHTML = '<span class="status-bullet ready"></span><span id="alarm-status-text">OFF</span>';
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
  btnResetSession: document.getElementById("btn-reset-session"),
  btnPlaceholderStart: document.getElementById("btn-placeholder-start"),
  btnStartRecord: document.getElementById("btn-start-record"),
  btnStopRecord: document.getElementById("btn-stop-record"),
  btnToggleSound: document.getElementById("btn-toggle-sound"),
  soundBtnText: document.getElementById("sound-btn-text"),
  btnTestAlarm: document.getElementById("btn-test-alarm"),

  // Recording UI
  recordingPill: document.getElementById("recording-pill"),
  recordingTimer: document.getElementById("recording-timer"),
  videoRecBadge: document.getElementById("video-rec-badge"),
  videoRecTimer: document.getElementById("video-rec-timer"),
  recordingStatusVal: document.getElementById("recording-status-val"),
  toastNotification: document.getElementById("toast-notification"),
  toastMessage: document.getElementById("toast-message"),

  // Summary Modal Elements
  summaryModal: document.getElementById("summary-modal"),
  btnCloseModal: document.getElementById("btn-close-modal"),
  btnModalDismiss: document.getElementById("btn-modal-dismiss"),
  modalSessionDuration: document.getElementById("modal-session-duration"),
  modalTotalBlinks: document.getElementById("modal-total-blinks"),
  modalDrowsyAlerts: document.getElementById("modal-drowsy-alerts"),
  modalDrowsyDuration: document.getElementById("modal-drowsy-duration"),

  errorBox: document.getElementById("error-message-box"),
  errorText: document.getElementById("error-text"),

  fpsBadge: document.getElementById("fps-badge"),
  resolutionBadge: document.getElementById("resolution-badge"),

  // State Badges
  driverStateBadge: document.getElementById("driver-state-badge"),
  driverStateDetail: document.getElementById("driver-state-detail"),
  closureDuration: document.getElementById("closure-duration"),
  closureProgress: document.getElementById("closure-progress"),
  alarmThresholdLabel: document.getElementById("alarm-threshold-label"),

  // Eye & Blink Telemetry
  eyeStatusBadge: document.getElementById("eye-status-badge"),
  blinkCountMain: document.getElementById("blink-count-main"),
  
  // Overview 4 Core Stat Cards
  statTotalBlinks: document.getElementById("stat-total-blinks"),
  statDrowsyAlerts: document.getElementById("stat-drowsy-alerts"),
  statDrowsyDuration: document.getElementById("stat-drowsy-duration"),
  statSessionTime: document.getElementById("stat-session-time"),

  avgEarVal: document.getElementById("avg-ear-val"),
  leftEarVal: document.getElementById("left-ear-val"),
  rightEarVal: document.getElementById("right-ear-val"),
  earThresholdVal: document.getElementById("ear-threshold-val"),

  // History Elements
  eventHistoryList: document.getElementById("event-history-list"),
  historyCountBadge: document.getElementById("history-count-badge"),

  // Controls & Tuning
  inputEarThreshold: document.getElementById("input-ear-threshold"),
  labelEarThreshold: document.getElementById("label-ear-threshold"),
  inputAlarmDuration: document.getElementById("input-alarm-duration"),
  labelAlarmDuration: document.getElementById("label-alarm-duration"),
  toggleLandmarks: document.getElementById("toggle-landmarks"),
  toggleMirror: document.getElementById("toggle-mirror")
};

// ==========================================================================
// MediaPipe Initialization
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
      numFaces: 2
    });

    isModelLoaded = true;
    elements.modelLoader.classList.add("hidden");
    elements.systemStatusIndicator.classList.add("active");
    elements.systemStatusText.textContent = "AI Model Ready";
  } catch (err) {
    console.error("Failed to load MediaPipe model:", err);
    elements.loaderStatus.textContent = "Failed to load model. Check network connection.";
    showError("Could not load MediaPipe AI model. Please check network connection and reload.");
  }
}

// ==========================================================================
// Event History Logging Functionality
// ==========================================================================
function getFormattedTime() {
  const now = new Date();
  const pad = (n) => String(n).padStart(2, '0');
  return `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
}

function addHistoryEvent(type, message) {
  const timeStr = getFormattedTime();
  const eventObj = { time: timeStr, type, message };

  eventHistory.unshift(eventObj);
  if (eventHistory.length > MAX_HISTORY_EVENTS) {
    eventHistory.pop();
  }

  renderEventHistory();
}

function renderEventHistory() {
  if (!elements.eventHistoryList) return;

  if (eventHistory.length === 0) {
    elements.eventHistoryList.innerHTML = '<div class="history-empty">No events logged yet. Start monitoring to track telemetry.</div>';
    elements.historyCountBadge.textContent = "0 Events";
    return;
  }

  elements.historyCountBadge.textContent = `${eventHistory.length} Events`;

  let html = "";
  for (const item of eventHistory) {
    let cssClass = "hist-info";
    if (item.type === "blink") cssClass = "hist-blink";
    else if (item.type === "drowsy") cssClass = "hist-drowsy";
    else if (item.type === "awake") cssClass = "hist-awake";
    else if (item.type === "noface") cssClass = "hist-noface";

    html += `
      <div class="history-item ${cssClass}">
        <span class="history-time font-mono">${item.time}</span>
        <span class="history-msg">&mdash; ${item.message}</span>
      </div>
    `;
  }
  elements.eventHistoryList.innerHTML = html;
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

  const v1 = euclideanDist(pts[1], pts[5]);
  const v2 = euclideanDist(pts[2], pts[4]);
  const h = euclideanDist(pts[0], pts[3]);

  if (h === 0 || isNaN(h)) return { ear: 0.0, pts };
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
// Webcam Stream Lifecycle
// ==========================================================================
async function startCamera() {
  initAudioContext();
  hideError();

  if (!isModelLoaded) {
    await initMediaPipe();
    if (!isModelLoaded) return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Camera API is not supported in this browser. Please ensure the website is accessed over a secure HTTPS connection.");
    return;
  }

  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false
    });
  } catch (err) {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    } catch (fallbackErr) {
      console.error("Camera access failure:", fallbackErr);
      let msg = "Could not access webcam. Please ensure camera permission is granted.";
      if (fallbackErr.name === "NotAllowedError" || fallbackErr.name === "PermissionDeniedError") {
        msg = "Camera permission denied. Please allow camera access in your browser site permissions.";
      } else if (fallbackErr.name === "NotFoundError" || fallbackErr.name === "DevicesNotFoundError") {
        msg = "No webcam device detected. Please connect a webcam and retry.";
      } else if (fallbackErr.name === "NotReadableError" || fallbackErr.name === "TrackStartError") {
        msg = "Webcam is already in use by another application or browser tab.";
      } else if (fallbackErr.name === "SecurityError") {
        msg = "Camera access blocked. Browsers require a secure HTTPS connection for camera access.";
      }
      showError(msg);
      return;
    }
  }

  elements.video.srcObject = stream;
  await elements.video.play();

  isCameraRunning = true;
  elements.cameraPlaceholder.classList.add("hidden");
  elements.btnStartCamera.disabled = true;
  elements.btnStopCamera.disabled = false;
  elements.btnStartRecord.disabled = false;
  elements.systemStatusText.textContent = "Monitoring Active";

  canvasElement.width = elements.video.videoWidth || 1280;
  canvasElement.height = elements.video.videoHeight || 720;
  elements.resolutionBadge.textContent = `${canvasElement.width} x ${canvasElement.height}`;

  startSessionTimer();
  addHistoryEvent("info", "Camera monitoring started");
  requestAnimationFrame(renderLoop);
}

function stopCamera() {
  if (isRecording) stopRecording();
  if (animationFrameId) {
    cancelAnimationFrame(animationFrameId);
    animationFrameId = null;
  }
  if (elements.video.srcObject) {
    elements.video.srcObject.getTracks().forEach(track => track.stop());
    elements.video.srcObject = null;
  }

  isCameraRunning = false;
  stopAlarmAudio();

  // Finalize active drowsy duration if currently drowsy
  if (isCurrentlyDrowsy && currentDrowsyEpisodeStart > 0) {
    const finalEpisode = (performance.now() / 1000.0) - currentDrowsyEpisodeStart;
    if (finalEpisode > 0) totalDrowsyDuration += finalEpisode;
    currentDrowsyEpisodeStart = 0;
  }

  stopSessionTimer();
  addHistoryEvent("info", "Camera monitoring stopped");

  // Show Session End Summary Modal
  showSessionSummaryModal();

  elements.btnStartCamera.disabled = false;
  elements.btnStopCamera.disabled = true;
  elements.btnStartRecord.disabled = true;
  elements.btnStopRecord.disabled = true;

  elements.cameraPlaceholder.classList.remove("hidden");
  elements.systemStatusText.textContent = "System Idle";
  elements.driverStateBadge.className = "state-banner state-idle";
  elements.driverStateBadge.textContent = "INACTIVE";
  elements.driverStateDetail.textContent = "Camera offline. Start camera to begin.";
  elements.eyeStatusBadge.className = "eye-status-badge eye-open";
  elements.eyeStatusBadge.textContent = "OPEN";
  elements.fpsBadge.textContent = "FPS: 0";
}

function showSessionSummaryModal() {
  const mins = Math.floor(sessionDurationSeconds / 60).toString().padStart(2, "0");
  const secs = (sessionDurationSeconds % 60).toString().padStart(2, "0");

  elements.modalSessionDuration.textContent = `${mins}:${secs}`;
  elements.modalTotalBlinks.textContent = blinkCount;
  elements.modalDrowsyAlerts.textContent = drowsinessAlertCount;
  elements.modalDrowsyDuration.textContent = `${totalDrowsyDuration.toFixed(1)} s`;

  elements.summaryModal.classList.remove("hidden");
}

function hideSessionSummaryModal() {
  elements.summaryModal.classList.add("hidden");
}

function resetSession() {
  blinkCount = 0;
  drowsinessAlertCount = 0;
  totalDrowsyDuration = 0;
  currentDrowsyEpisodeStart = 0;
  drowsinessClosedStartTime = 0;
  isCurrentlyDrowsy = false;
  missingFramesCount = 0;
  sessionDurationSeconds = 0;

  if (isCameraRunning) {
    sessionStartTime = performance.now();
  } else {
    sessionStartTime = null;
  }

  stopAlarmAudio();

  // Reset UI Displays
  elements.statTotalBlinks.textContent = "0";
  elements.statDrowsyAlerts.textContent = "0";
  elements.statDrowsyDuration.textContent = "0.0 s";
  elements.statSessionTime.textContent = "00:00";
  elements.blinkCountMain.textContent = "0";
  elements.closureDuration.textContent = "0.00 s";
  elements.closureProgress.style.width = "0%";

  elements.alarmBanner.classList.add("hidden");
  elements.emergencyOverlay.classList.add("hidden");

  eventHistory.length = 0;
  addHistoryEvent("info", "Session statistics reset");
  showToast("Session statistics reset successfully.");
}

// ==========================================================================
// 1. Enhanced Blink Detection (OPEN -> CLOSED -> OPEN)
// ==========================================================================
function processBlinkDetection(bothEyesClosed, nowSec) {
  if (bothEyesClosed) {
    if (eyeState === "OPEN") {
      eyeState = "CLOSED";
      eyeClosedStartTime = nowSec;
      elements.eyeStatusBadge.className = "eye-status-badge eye-closed";
      elements.eyeStatusBadge.textContent = "CLOSED";
    }
  } else {
    if (eyeState === "CLOSED") {
      const closedDuration = nowSec - eyeClosedStartTime;
      const timeSinceLastBlink = nowSec - lastBlinkEndTime;

      if (closedDuration >= CONFIG.MIN_BLINK_DURATION &&
          closedDuration <= CONFIG.MAX_BLINK_DURATION &&
          timeSinceLastBlink >= CONFIG.BLINK_COOLDOWN) {

        blinkCount++;
        lastBlinkEndTime = nowSec;

        elements.blinkCountMain.textContent = blinkCount;
        elements.statTotalBlinks.textContent = blinkCount;

        addHistoryEvent("blink", "Blink detected");
        triggerBlinkAnimation();
      }

      eyeState = "OPEN";
      eyeClosedStartTime = 0;
      elements.eyeStatusBadge.className = "eye-status-badge eye-open";
      elements.eyeStatusBadge.textContent = "OPEN";
    }
  }
}

function triggerBlinkAnimation() {
  elements.blinkCountMain.classList.add("blink-flash");
  elements.statTotalBlinks.classList.add("blink-flash");
  setTimeout(() => {
    elements.blinkCountMain.classList.remove("blink-flash");
    elements.statTotalBlinks.classList.remove("blink-flash");
  }, 250);
}

// ==========================================================================
// 2. Reliable Drowsiness Engine
// ==========================================================================
function processDrowsinessDetection(faceDetected, bothEyesClosed, avgEar, nowSec) {
  if (!faceDetected) {
    if (missingFramesCount > CONFIG.MAX_MISSING_FRAMES) {
      if (isCurrentlyDrowsy && currentDrowsyEpisodeStart > 0) {
        totalDrowsyDuration += (nowSec - currentDrowsyEpisodeStart);
        currentDrowsyEpisodeStart = 0;
      }

      drowsinessClosedStartTime = 0;
      isCurrentlyDrowsy = false;
      stopAlarmAudio();

      elements.driverStateBadge.className = "state-banner state-no-face";
      elements.driverStateBadge.textContent = "FACE NOT DETECTED";
      elements.driverStateDetail.textContent = "Please position face clearly within the camera frame.";

      elements.alarmBanner.classList.add("hidden");
      elements.emergencyOverlay.classList.add("hidden");
      elements.closureDuration.textContent = "0.00 s";
      elements.closureProgress.style.width = "0%";
      elements.eyeStatusBadge.className = "eye-status-badge eye-not-tracked";
      elements.eyeStatusBadge.textContent = "LOST";
    }
    return;
  }

  if (bothEyesClosed) {
    if (drowsinessClosedStartTime === 0) {
      drowsinessClosedStartTime = nowSec;
    }

    const elapsedClosed = nowSec - drowsinessClosedStartTime;
    elements.closureDuration.textContent = `${elapsedClosed.toFixed(2)} s`;

    const progressPercent = Math.min(100, (elapsedClosed / CONFIG.DROWSINESS_DURATION) * 100);
    elements.closureProgress.style.width = `${progressPercent}%`;

    if (elapsedClosed >= CONFIG.DROWSINESS_DURATION) {
      if (!isCurrentlyDrowsy) {
        isCurrentlyDrowsy = true;
        drowsinessAlertCount++;
        currentDrowsyEpisodeStart = nowSec;
        elements.statDrowsyAlerts.textContent = drowsinessAlertCount;
        addHistoryEvent("drowsy", `Drowsiness detected (Alert #${drowsinessAlertCount})`);
      }

      // Live accumulate active drowsy duration
      const activeEpisode = nowSec - currentDrowsyEpisodeStart;
      const liveTotal = totalDrowsyDuration + activeEpisode;
      elements.statDrowsyDuration.textContent = `${liveTotal.toFixed(1)} s`;

      elements.driverStateBadge.className = "state-banner state-drowsy";
      elements.driverStateBadge.textContent = "DROWSY";
      elements.driverStateDetail.textContent = `Continuous closure: ${elapsedClosed.toFixed(1)}s (Threshold: ${CONFIG.DROWSINESS_DURATION.toFixed(1)}s)`;

      elements.alarmBanner.classList.remove("hidden");
      elements.emergencyOverlay.classList.remove("hidden");
      startAlarmAudio();
    } else {
      elements.driverStateBadge.className = "state-banner state-closed";
      elements.driverStateBadge.textContent = "EYES CLOSED";
      elements.driverStateDetail.textContent = `Closure duration: ${elapsedClosed.toFixed(1)}s (Alarm in: ${(CONFIG.DROWSINESS_DURATION - elapsedClosed).toFixed(1)}s)`;

      elements.alarmBanner.classList.add("hidden");
      elements.emergencyOverlay.classList.add("hidden");
      stopAlarmAudio();
    }
  } else {
    // Eyes OPEN
    if (isCurrentlyDrowsy && currentDrowsyEpisodeStart > 0) {
      totalDrowsyDuration += (nowSec - currentDrowsyEpisodeStart);
      currentDrowsyEpisodeStart = 0;
      elements.statDrowsyDuration.textContent = `${totalDrowsyDuration.toFixed(1)} s`;
      addHistoryEvent("awake", "Driver awake (Alarm stopped)");
    }

    drowsinessClosedStartTime = 0;
    isCurrentlyDrowsy = false;
    stopAlarmAudio();

    elements.closureDuration.textContent = "0.00 s";
    elements.closureProgress.style.width = "0%";

    elements.driverStateBadge.className = "state-banner state-awake";
    elements.driverStateBadge.textContent = "AWAKE";
    elements.driverStateDetail.textContent = `Driver attentive & alert (Average EAR: ${avgEar.toFixed(2)})`;

    elements.alarmBanner.classList.add("hidden");
    elements.emergencyOverlay.classList.add("hidden");
  }
}

// ==========================================================================
// MediaRecorder Video Recording Implementation
// ==========================================================================
function getTimestampedFilename() {
  const now = new Date();
  const pad = (n) => String(n).padStart(2, '0');
  const yyyy = now.getFullYear();
  const mm = pad(now.getMonth() + 1);
  const dd = pad(now.getDate());
  const hh = pad(now.getHours());
  const min = pad(now.getMinutes());
  const ss = pad(now.getSeconds());
  return `drowsiness_recording_${yyyy}-${mm}-${dd}_${hh}-${min}-${ss}.webm`;
}

function startRecording() {
  if (!isCameraRunning) {
    showError("Please start the camera before recording.");
    return;
  }
  if (isRecording) return;

  try {
    recordedChunks = [];
    let streamToRecord = (canvasElement && typeof canvasElement.captureStream === "function")
      ? canvasElement.captureStream(30)
      : elements.video.srcObject;

    const supportedMime = [
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8',
      'video/webm',
      'video/mp4'
    ].find(type => MediaRecorder.isTypeSupported(type)) || '';

    mediaRecorder = new MediaRecorder(streamToRecord, supportedMime ? { mimeType: supportedMime } : {});

    mediaRecorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) recordedChunks.push(event.data);
    };

    mediaRecorder.onstop = () => {
      if (recordedChunks.length === 0) return;
      const blob = new Blob(recordedChunks, { type: supportedMime || 'video/webm' });
      const downloadUrl = URL.createObjectURL(blob);
      const filename = getTimestampedFilename();

      const a = document.createElement("a");
      a.style.display = "none";
      a.href = downloadUrl;
      a.download = filename;
      document.body.appendChild(a);
      a.click();

      setTimeout(() => {
        document.body.removeChild(a);
        URL.revokeObjectURL(downloadUrl);
      }, 1000);

      addHistoryEvent("info", "Video recording saved");
      showToast("Recording saved successfully.");
    };

    mediaRecorder.start(1000);
    isRecording = true;
    elements.btnStartRecord.disabled = true;
    elements.btnStopRecord.disabled = false;
    elements.recordingPill.classList.remove("hidden");
    elements.videoRecBadge.classList.remove("hidden");
    elements.recordingStatusVal.innerHTML = '<span class="status-bullet recording"></span><span id="recording-status-text" style="color:#f87171">RECORDING</span>';

    recordingStartTime = performance.now();
    addHistoryEvent("info", "Video recording started");

    if (recordingTimerInterval) clearInterval(recordingTimerInterval);
    recordingTimerInterval = setInterval(() => {
      if (!recordingStartTime) return;
      const elapsed = Math.floor((performance.now() - recordingStartTime) / 1000);
      const mins = Math.floor(elapsed / 60).toString().padStart(2, "0");
      const secs = (elapsed % 60).toString().padStart(2, "0");
      const timeStr = `${mins}:${secs}`;
      elements.recordingTimer.textContent = timeStr;
      elements.videoRecTimer.textContent = timeStr;
    }, 1000);
  } catch (err) {
    showError("Could not start video recording: " + err.message);
  }
}

function stopRecording() {
  if (!isRecording || !mediaRecorder) return;
  try {
    if (mediaRecorder.state !== "inactive") mediaRecorder.stop();
  } catch (err) {
    console.warn("Error stopping recorder:", err);
  }
  isRecording = false;
  if (recordingTimerInterval) {
    clearInterval(recordingTimerInterval);
    recordingTimerInterval = null;
  }
  elements.btnStartRecord.disabled = !isCameraRunning;
  elements.btnStopRecord.disabled = true;
  elements.recordingPill.classList.add("hidden");
  elements.videoRecBadge.classList.add("hidden");
  elements.recordingStatusVal.innerHTML = '<span class="status-bullet ready"></span><span id="recording-status-text">OFF</span>';
}

function showToast(message) {
  elements.toastMessage.textContent = message;
  elements.toastNotification.classList.remove("hidden");
  setTimeout(() => {
    elements.toastNotification.classList.add("hidden");
  }, 4000);
}

// ==========================================================================
// Main Vision Loop
// ==========================================================================
async function renderLoop() {
  if (!isCameraRunning) return;

  const now = performance.now();
  const nowSec = now / 1000.0;

  frameCount++;
  if (now - lastFpsUpdateTime >= 1000) {
    currentFps = Math.round((frameCount * 1000) / (now - lastFpsUpdateTime));
    elements.fpsBadge.textContent = `FPS: ${currentFps}`;
    frameCount = 0;
    lastFpsUpdateTime = now;
  }

  const width = canvasElement.width;
  const height = canvasElement.height;

  canvasCtx.save();
  if (isMirrorMode) {
    canvasCtx.translate(width, 0);
    canvasCtx.scale(-1, 1);
  }
  canvasCtx.drawImage(elements.video, 0, 0, width, height);
  canvasCtx.restore();

  let bothEyesClosed = false;
  let avgEar = 0;
  let leftEar = 0;
  let rightEar = 0;
  let faceDetected = false;

  try {
    const detectionResult = faceLandmarker.detectForVideo(elements.video, now);
    const primaryFace = selectPrimaryDriverFace(detectionResult.faceLandmarks, width, height);

    if (primaryFace) {
      faceDetected = true;
      missingFramesCount = 0;

      const leftResult = calculateEAR(primaryFace, LEFT_EYE_INDICES, width, height);
      const rightResult = calculateEAR(primaryFace, RIGHT_EYE_INDICES, width, height);

      leftEar = leftResult.ear;
      rightEar = rightResult.ear;
      const rawAvgEar = (leftEar + rightEar) / 2.0;

      recentEarValues.push(rawAvgEar);
      if (recentEarValues.length > EAR_SMOOTHING_WINDOW) recentEarValues.shift();
      avgEar = recentEarValues.reduce((a, b) => a + b, 0) / recentEarValues.length;

      bothEyesClosed = (leftEar < CONFIG.EAR_THRESHOLD) && (rightEar < CONFIG.EAR_THRESHOLD) && (avgEar < CONFIG.EAR_THRESHOLD);

      elements.avgEarVal.textContent = avgEar.toFixed(2);
      elements.leftEarVal.textContent = leftEar.toFixed(2);
      elements.rightEarVal.textContent = rightEar.toFixed(2);

      if (showLandmarks) {
        drawHUDOverlays(primaryFace, leftResult.pts, rightResult.pts, width, height, avgEar, bothEyesClosed);
      }
    } else {
      faceDetected = false;
      missingFramesCount++;
      elements.avgEarVal.textContent = "0.00";
      elements.leftEarVal.textContent = "0.00";
      elements.rightEarVal.textContent = "0.00";
    }
  } catch (err) {
    console.error("Frame processing error:", err);
  }

  // 1. Process Blink Counter (Only when face is reliably tracked)
  if (faceDetected) {
    processBlinkDetection(bothEyesClosed, nowSec);
  }

  // 2. Process Reliable Drowsiness Engine
  processDrowsinessDetection(faceDetected, bothEyesClosed, avgEar, nowSec);

  // 3. Update Rolling Waveform
  earHistory.push(avgEar);
  if (earHistory.length > EAR_HISTORY_LENGTH) earHistory.shift();
  drawEARChart();

  animationFrameId = requestAnimationFrame(renderLoop);
}

function drawHUDOverlays(landmarks, leftPts, rightPts, width, height, avgEar, eyesClosed) {
  canvasCtx.save();
  const mapX = (x) => isMirrorMode ? width - x : x;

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

  const bracketLen = 22;
  canvasCtx.strokeStyle = eyesClosed ? "#ef4444" : "#10b981";
  canvasCtx.lineWidth = 3;
  canvasCtx.beginPath();
  canvasCtx.moveTo(drawMinX, faceMinY + bracketLen);
  canvasCtx.lineTo(drawMinX, faceMinY);
  canvasCtx.lineTo(drawMinX + bracketLen, faceMinY);
  canvasCtx.stroke();

  canvasCtx.beginPath();
  canvasCtx.moveTo(drawMinX + drawFaceWidth - bracketLen, faceMinY);
  canvasCtx.lineTo(drawMinX + drawFaceWidth, faceMinY);
  canvasCtx.lineTo(drawMinX + drawFaceWidth, faceMinY + bracketLen);
  canvasCtx.stroke();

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

  canvasCtx.fillStyle = "rgba(9, 13, 22, 0.8)";
  canvasCtx.fillRect(20, 20, 260, 76);
  canvasCtx.strokeStyle = "rgba(255, 255, 255, 0.15)";
  canvasCtx.strokeRect(20, 20, 260, 76);

  canvasCtx.font = "bold 15px 'JetBrains Mono', monospace";
  canvasCtx.fillStyle = eyesClosed ? (isCurrentlyDrowsy ? "#ef4444" : "#f59e0b") : "#10b981";
  canvasCtx.fillText(`STATUS: ${eyesClosed ? (isCurrentlyDrowsy ? "DROWSY" : "EYES CLOSED") : "AWAKE"}`, 35, 46);

  canvasCtx.font = "13px 'Plus Jakarta Sans', sans-serif";
  canvasCtx.fillStyle = "#9ca3af";
  canvasCtx.fillText(`EAR: ${avgEar.toFixed(2)} | BLINKS: ${blinkCount}`, 35, 70);

  canvasCtx.restore();
}

function drawEARChart() {
  if (!chartCtx) return;
  const w = chartCanvas.width;
  const h = chartCanvas.height;

  chartCtx.clearRect(0, 0, w, h);
  chartCtx.strokeStyle = "rgba(255, 255, 255, 0.06)";
  chartCtx.lineWidth = 1;
  chartCtx.beginPath();
  chartCtx.moveTo(0, h / 2);
  chartCtx.lineTo(w, h / 2);
  chartCtx.stroke();

  const thresholdY = h - (CONFIG.EAR_THRESHOLD / 0.4) * h;
  chartCtx.save();
  chartCtx.setLineDash([4, 4]);
  chartCtx.strokeStyle = "rgba(239, 68, 68, 0.8)";
  chartCtx.lineWidth = 1.5;
  chartCtx.beginPath();
  chartCtx.moveTo(0, thresholdY);
  chartCtx.lineTo(w, thresholdY);
  chartCtx.stroke();
  chartCtx.restore();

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

function startSessionTimer() {
  sessionStartTime = performance.now();
  sessionDurationSeconds = 0;
  if (sessionTimerInterval) clearInterval(sessionTimerInterval);

  sessionTimerInterval = setInterval(() => {
    if (!sessionStartTime) return;
    sessionDurationSeconds = Math.floor((performance.now() - sessionStartTime) / 1000);
    const mins = Math.floor(sessionDurationSeconds / 60).toString().padStart(2, "0");
    const secs = (sessionDurationSeconds % 60).toString().padStart(2, "0");
    const timeStr = `${mins}:${secs}`;
    elements.statSessionTime.textContent = timeStr;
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

function setupEventListeners() {
  document.addEventListener("click", () => {
    initAudioContext();
  }, { once: true });

  elements.btnStartCamera.addEventListener("click", startCamera);
  elements.btnStopCamera.addEventListener("click", stopCamera);
  elements.btnResetSession.addEventListener("click", resetSession);
  elements.btnPlaceholderStart.addEventListener("click", startCamera);

  elements.btnStartRecord.addEventListener("click", startRecording);
  elements.btnStopRecord.addEventListener("click", stopRecording);

  // Modal dismiss buttons
  elements.btnCloseModal.addEventListener("click", hideSessionSummaryModal);
  elements.btnModalDismiss.addEventListener("click", hideSessionSummaryModal);

  elements.btnToggleSound.addEventListener("click", () => {
    isSoundEnabled = !isSoundEnabled;
    elements.soundBtnText.textContent = `Audio: ${isSoundEnabled ? "ON" : "OFF"}`;
    elements.btnToggleSound.classList.toggle("btn-secondary", isSoundEnabled);
    elements.btnToggleSound.classList.toggle("btn-outline", !isSoundEnabled);
    if (!isSoundEnabled) stopAlarmAudio();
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
    CONFIG.EAR_THRESHOLD = parseFloat(e.target.value);
    elements.labelEarThreshold.textContent = CONFIG.EAR_THRESHOLD.toFixed(2);
    elements.earThresholdVal.textContent = CONFIG.EAR_THRESHOLD.toFixed(2);
  });

  elements.inputAlarmDuration.addEventListener("input", (e) => {
    CONFIG.DROWSINESS_DURATION = parseFloat(e.target.value);
    elements.labelAlarmDuration.textContent = `${CONFIG.DROWSINESS_DURATION.toFixed(1)}s`;
    elements.alarmThresholdLabel.textContent = `Drowsy Alarm Threshold: ${CONFIG.DROWSINESS_DURATION.toFixed(1)}s`;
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
