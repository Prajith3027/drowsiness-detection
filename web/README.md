# SafeDrive AI &bull; Web Driver Drowsiness Detection

A real-time, browser-native Driver Drowsiness and Alertness Detection dashboard powered by Google MediaPipe Face Landmarker.

---

## 🌟 Features

- **Browser-Native AI Detection**: Runs directly in Google Chrome / Edge / Firefox using WebAssembly and WebGL/GPU acceleration — no backend or Python server required for processing.
- **Identical Logic to Python Desktop Reference**:
  - Exact same 6 landmark coordinates per eye.
  - Same Euclidean Eye Aspect Ratio (EAR) formula: $\text{EAR} = \frac{v_1 + v_2}{2 \cdot h}$.
  - Same threshold calibration (`EAR < 0.21`).
  - Distinguishes brief blinks from continuous closures ($\ge 2.0\text{s}$).
- **Automotive Cockpit Telemetry UI**:
  - Live HUD viewport with facial mesh, eye bounding boxes, and EAR telemetry overlay.
  - Driver State Indicator: **AWAKE** (Green), **EYES CLOSED** (Amber caution + live closure timer), **DROWSY** (Flashing Red Alert).
  - Web Audio API Alarm Synthesizer: 2500 Hz pulsating emergency tone matching the Python Windows beep, stopping immediately when eyes open.
  - Real-time rolling EAR waveform chart with threshold indicator.
  - Telemetry metrics: Blink counter, drowsy event tracker, monitoring timer, and FPS monitor.
  - Real-time sensitivity & threshold tuning sliders.

---

## 📂 File Structure

| File | Role |
| :--- | :--- |
| [`index.html`](file:///c:/Users/LENOVO/OneDrive/文档/Projects/Drowsiness%20detection/web/index.html) | Semantic UI structure, telemetry dashboard grid, and HUD overlay canvas |
| [`style.css`](file:///c:/Users/LENOVO/OneDrive/文档/Projects/Drowsiness%20detection/web/style.css) | Dark automotive glassmorphism theme, responsiveness, and alert animations |
| [`app.js`](file:///c:/Users/LENOVO/OneDrive/文档/Projects/Drowsiness%20detection/web/app.js) | MediaPipe FaceLandmarker pipeline, EAR math, Web Audio API tone generator, and state engine |

---

## 🚀 How to Run Locally

Because modern web browsers require a secure origin (`http://localhost` or `https://`) to grant webcam access (`navigator.mediaDevices.getUserMedia`) and load ES module / WebAssembly scripts:

### Method 1: Using Python built-in HTTP server (Recommended)
1. Open a terminal or command prompt in this repository folder:
   ```bash
   python -m http.server 8000
   ```
2. Open your web browser and navigate to:
   [http://localhost:8000/web/](http://localhost:8000/web/)
3. Click **"Start Camera"** and grant camera permission when prompted.

---

### Method 2: Using Node.js / `npx serve`
```bash
npx serve .
```
Then open the displayed local URL (e.g., `http://localhost:3000/web/`).

---

### Method 3: VS Code / IDE Live Server
Right-click [`web/index.html`](file:///c:/Users/LENOVO/OneDrive/文档/Projects/Drowsiness%20detection/web/index.html) and select **"Open with Live Server"**.
