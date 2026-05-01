# Driver Drowsiness Detection

This is a complete, beginner-friendly Python project for detecting driver drowsiness using a webcam and OpenCV.

## Features
- Captures live video feed from your webcam.
- Detects the driver's face and eyes using Haar Cascades in real-time.
- Tracks how long the eyes have been closed or not detected.
- Shows an "Awake" text on the screen when the driver's eyes are open.
- Triggers a "Drowsiness Alert!" if the eyes stay closed or look away for 2 seconds continuously.
- Draws rectangles around the face and eyes.
- Quits gracefully when you press the `ESC` key.

## Requirements and Installation

Before running the code, you need to have Python installed on your computer.

1. **Install the required packages:**
   Open your terminal or command prompt and run the following command to install `opencv-python`:
   ```bash
   pip install opencv-python
   ```
   Or install from the requirements file:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

1. Open a terminal or command prompt in this directory.
2. Run the Python script:
   ```bash
   python drowsiness_detector.py
   ```
3. A live video window will open. Make sure your face and eyes are visible.
4. Try closing your eyes for 2 seconds to test the drowsiness alert!
5. To exit the program, make sure the camera window is active and press the **`ESC`** key.

## How it works
The code uses OpenCV's pre-trained Haar Cascades to find faces and eyes in video frames. It converts the image to grayscale to improve detection speed. Once a face is found, it searches for eyes within the upper area of the face. If eyes are not found for a continuous duration of 2 seconds, it triggers the drowsiness alert.

All the code is thoroughly commented to explain each step.
