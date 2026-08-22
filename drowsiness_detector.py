import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import threading # Added for playing sound without freezing video
import winsound # Added for the beep sound alarm on Windows

# --- Configuration Points ---
# EAR threshold below which the eyes are considered closed. 
# You can tweak this value (usually between 0.18 and 0.25)
EAR_THRESHOLD = 0.21
# How long the eyes must be closed continuously to trigger the alarm (in seconds)
CLOSED_DURATION_ALARM = 2.0

# --- Sound Alarm Configuration ---
# Global variable to control the alarm thread
alarm_on = False

def play_alarm():
    """
    Function to play the beep sound continuously in a separate thread.
    This prevents the video stream from freezing while the sound plays.
    """
    global alarm_on
    while alarm_on:
        # winsound.Beep(frequency, duration_in_ms)
        winsound.Beep(2500, 500)

# --- Initialize New MediaPipe Tasks API ---
# In modern python versions, MediaPipe has removed the old "solutions" API.
# Now we use the official Tasks API with the downloaded model.
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face_landmarker.task')
with open(model_path, 'rb') as f:
    model_data = f.read()
base_options = python.BaseOptions(model_asset_buffer=model_data)
options = vision.FaceLandmarkerOptions(base_options=base_options,
                                       output_face_blendshapes=False,
                                       output_facial_transformation_matrixes=False,
                                       num_faces=1)
face_landmarker = vision.FaceLandmarker.create_from_options(options)

# --- Define Landmark Indices ---
# Right eye points (seen on the left of the camera image) 
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]

# Left eye points (seen on the right of the camera image)
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

def calculate_ear(landmarks, eye_indices, image_width, image_height):
    """
    Calculates the Eye Aspect Ratio (EAR) which drops to a small number
    when eyes are closed, but is relatively constant otherwise.
    """
    eye_pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        x, y = int(lm.x * image_width), int(lm.y * image_height)
        eye_pts.append((x, y))

    # Calculate vertical distances (numerator)
    v1 = np.linalg.norm(np.array(eye_pts[1]) - np.array(eye_pts[5]))
    v2 = np.linalg.norm(np.array(eye_pts[2]) - np.array(eye_pts[4]))
    
    # Calculate horizontal distance (denominator)
    h = np.linalg.norm(np.array(eye_pts[0]) - np.array(eye_pts[3]))
    
    # Prevent division by zero just in case
    if h == 0:  
        return 0.0, eye_pts
    
    # Eye aspect ratio (EAR) formula
    ear = (v1 + v2) / (2.0 * h)
    return ear, eye_pts

def get_bounding_box(points):
    """ Returns the bounding box coordinates given a list of points. """
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)

def enhance_frame(frame):
    """ Optionally apply a small contrast and brightness adjustment """
    return cv2.convertScaleAbs(frame, alpha=1.1, beta=10)

# Start Video Capture
cap = cv2.VideoCapture(0)

# Try to set camera to higher resolution for better landmark detection quality
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Variables to track closed eyes duration
eyes_closed_start_time = 0
is_drowsy = False

print("Press 'ESC' or 'q' to exit the application.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from webcam.")
        break
        
    # Flip the frame horizontally for a mirror effect & adjust lighting slightly
    frame = cv2.flip(frame, 1)
    frame = enhance_frame(frame)

    image_height, image_width, _ = frame.shape
    
    # Format the image correctly for the Tasks API
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # Perform face landmark detection
    detection_result = face_landmarker.detect(mp_image)

    eyes_are_closed = False

    if detection_result.face_landmarks:
        for face_landmarks in detection_result.face_landmarks:
            # 1. Calculate EAR for both left and right eye
            left_ear, left_pts = calculate_ear(face_landmarks, LEFT_EYE_INDICES, image_width, image_height)
            right_ear, right_pts = calculate_ear(face_landmarks, RIGHT_EYE_INDICES, image_width, image_height)
            
            # Average the EAR of both eyes
            avg_ear = (left_ear + right_ear) / 2.0

            # 2. Draw Bounding Boxes using face landmarks
            all_xs = [int(lm.x * image_width) for lm in face_landmarks]
            all_ys = [int(lm.y * image_height) for lm in face_landmarks]
            
            face_xmin, face_ymin = max(0, min(all_xs)-20), max(0, min(all_ys)-20)
            face_xmax, face_ymax = min(image_width, max(all_xs)+20), min(image_height, max(all_ys)+20)
            cv2.rectangle(frame, (face_xmin, face_ymin), (face_xmax, face_ymax), (255, 0, 0), 2)
            
            # Draw green bounding boxes around both eyes
            rx_min, ry_min, rx_max, ry_max = get_bounding_box(right_pts)
            lx_min, ly_min, lx_max, ly_max = get_bounding_box(left_pts)
            cv2.rectangle(frame, (rx_min-5, ry_min-5), (rx_max+5, ry_max+5), (0, 255, 0), 1)
            cv2.rectangle(frame, (lx_min-5, ly_min-5), (lx_max+5, ly_max+5), (0, 255, 0), 1)

            # 3. Check for closing of eyes against threshold
            if avg_ear < EAR_THRESHOLD:
                eyes_are_closed = True
            else:
                eyes_are_closed = False

            # Optional: Display the EAR live on the screen for tuning purpose
            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (image_width - 150, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    else:
        # If no face is detected, we consider the driver un-attentive
        eyes_are_closed = True

    # --- Time logic to ignore blinking, but detect drowsy prolonged closure ---
    current_time = time.time()
    
    # Defaults
    status_text = "Awake"
    text_color = (0, 255, 0) # Green

    if eyes_are_closed:
        if eyes_closed_start_time == 0:
            # Start timer precisely when eyes close for the first frame
            eyes_closed_start_time = current_time
            status_text = "Eyes Closed"
            text_color = (0, 165, 255) # Orange 
        else:
            # Calculate how long the eyes have been closed
            elapsed_time = current_time - eyes_closed_start_time
            if elapsed_time >= CLOSED_DURATION_ALARM:
                # Driver fell asleep
                is_drowsy = True
            else:
                # Normal blinking or looking away briefly
                status_text = "Eyes Closed"
                text_color = (0, 165, 255) # Orange
    else:
        # Eyes opened back up, reset everything!
        eyes_closed_start_time = 0 
        is_drowsy = False
        alarm_on = False # Stop the alarm if it was playing

    # --- Draw Overlays on the Frame based on Status ---
    if is_drowsy:
        status_text = "Drowsiness Alert!" # Added '!' as requested
        text_color = (0, 0, 255) # Red
        # Also draw a big warning text in the center
        cv2.putText(frame, "WAKE UP!", (image_width // 2 - 120, image_height // 2), 
                    cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 0, 255), 4)
                    
        # --- Trigger Sound Alarm ---
        # If alarm is not already playing, start it in a new thread
        if not alarm_on:
            alarm_on = True
            alarm_thread = threading.Thread(target=play_alarm)
            alarm_thread.daemon = True # Daemon thread stops when main program exits
            alarm_thread.start()

    # Display the current status at top-left
    cv2.putText(frame, f"Status: {status_text}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, text_color, 3)

    # Show the frame in the live window we created
    cv2.imshow("Drowsiness Detection - MediaPipe", frame)

    # Check for ESC (27) or 'q' (113) key press to exit safely
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        print("Key pressed. Exiting...")
        alarm_on = False # Ensure alarm stops when exiting
        break

# Release all resources properly
cap.release()
cv2.destroyAllWindows()

# CRITICAL WINDOWS FIX: Pump the OS event queue so the window actually closes instantly!
for _ in range(10):
    cv2.waitKey(1)
