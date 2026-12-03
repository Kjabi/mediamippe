"""import cv2
import mediapipe as mp
import numpy as np
import joblib
import csv
import os
from datetime import datetime

# Paths
classifier_path = "practicereco/dataset/face_landmark_classifier.pkl"
attendance_csv = "practicereco/attendance.csv"

# Load classifier
clf = joblib.load(classifier_path)

# MediaPipe models
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Initialize
face_mesh = mp_face.FaceMesh(
    static_image_mode=False, 
    max_num_faces=1, 
    min_detection_confidence=0.8,  # Increased detection confidence
    min_tracking_confidence=0.8    # Increased tracking confidence
)
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7, 
    min_tracking_confidence=0.7
)

# Create CSV if not exists
if not os.path.exists(attendance_csv):
    with open(attendance_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Time"])

def mark_attendance(name):
    # Check if already marked today
    today = datetime.now().strftime("%Y-%m-%d")
    already_marked = False
    
    try:
        with open(attendance_csv, 'r') as f:
            reader = csv.reader(f)
            next(reader, None)  # Skip header
            for row in reader:
                if len(row) >= 2 and row[0] == name and row[1].startswith(today):
                    already_marked = True
                    break
    except FileNotFoundError:
        pass
    
    if not already_marked:
        with open(attendance_csv, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        print(f"Marked present: {name}")
        return True
    return False

def is_thumbs_up(hand_landmarks, handedness):
    # Get landmark coordinates
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.append([lm.x, lm.y])
    landmarks = np.array(landmarks)
    
    # Thumb landmarks
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]
    
    # Other fingers landmarks
    index_pip = landmarks[6]
    middle_pip = landmarks[10]
    ring_pip = landmarks[14]
    pinky_pip = landmarks[18]
    
    # Determine if it's a left or right hand
    is_right_hand = handedness.classification[0].label == "Right"
    
    # Calculate thumb direction vector
    thumb_direction = thumb_tip - thumb_ip
    
    # Calculate thumb angle relative to horizontal
    angle = np.degrees(np.arctan2(thumb_direction[1], thumb_direction[0]))
    
    # For right hand: thumb should point left (negative angle)
    # For left hand: thumb should point right (positive angle)
    if is_right_hand:
        thumb_up = angle < -30  # Thumb pointing left/up for right hand
    else:
        thumb_up = angle > 30   # Thumb pointing right/up for left hand
    
    # Check if other fingers are closed (PIP joints below thumb MCP)
    fingers_closed = (
        index_pip[1] > thumb_mcp[1] and  # Index finger PIP below thumb MCP
        middle_pip[1] > thumb_mcp[1] and # Middle finger PIP below thumb MCP
        ring_pip[1] > thumb_mcp[1] and   # Ring finger PIP below thumb MCP
        pinky_pip[1] > thumb_mcp[1]      # Pinky finger PIP below thumb MCP
    )
    
    return thumb_up and fingers_closed

# Start webcam
cap = cv2.VideoCapture(0)
# Set higher resolution for better detection
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# For tracking attendance marking to avoid multiple marks
attendance_marked = {}
mark_cooldown = 5  # seconds

# For smoothing face recognition results
name_history = []
confidence_history = []
history_length = 5  # Number of frames to average

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    # Flip frame for mirror effect
    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Face recognition
    face_results = face_mesh.process(frame_rgb)
    name = "Unknown"
    confidence = 0
    
    if face_results.multi_face_landmarks:
        for face_landmarks in face_results.multi_face_landmarks:
            landmarks = []
            for lm in face_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            landmarks = np.array(landmarks).reshape(1, -1)
            
            # Get prediction and confidence
            if hasattr(clf, 'predict_proba'):
                probs = clf.predict_proba(landmarks)
                confidence = np.max(probs)
                predicted_name = clf.predict(landmarks)[0]
                
                # Only accept predictions with high confidence
                if confidence > 0.7:  # Increased threshold for better accuracy
                    name = predicted_name
                else:
                    name = "Unknown"
                    confidence = 0
            else:
                # If no probability method, just use prediction
                name = clf.predict(landmarks)[0]
                confidence = 1.0  # Assume high confidence if no proba available
            
            # Add to history for smoothing
            name_history.append(name)
            confidence_history.append(confidence)
            
            # Keep only the most recent frames
            if len(name_history) > history_length:
                name_history.pop(0)
                confidence_history.pop(0)
            
            # Use majority voting for name and average for confidence
            if len(name_history) > 0:
                # Get the most common name in history
                unique_names, counts = np.unique(name_history, return_counts=True)
                name = unique_names[np.argmax(counts)]
                
                # Get average confidence for the selected name
                name_confidences = [conf for n, conf in zip(name_history, confidence_history) if n == name]
                confidence = np.mean(name_confidences) if name_confidences else 0
            
            # Only draw landmarks if confidence is high enough
            if confidence > 0.7:  # Increased threshold
                mp_drawing.draw_landmarks(
                    frame, 
                    face_landmarks, 
                    mp_face.FACEMESH_TESSELATION,
                    None,
                    mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )
    
    # Hand detection
    hand_results = hands.process(frame_rgb)
    thumbs_up_detected = False
    handedness_text = ""
    
    if hand_results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
            handedness = hand_results.multi_handedness[idx]
            handedness_text = handedness.classification[0].label
            
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
            
            if is_thumbs_up(hand_landmarks, handedness):
                thumbs_up_detected = True
                # Draw a circle at thumb tip
                h, w, c = frame.shape
                thumb_tip = hand_landmarks.landmark[4]
                cx, cy = int(thumb_tip.x * w), int(thumb_tip.y * h)
                cv2.circle(frame, (cx, cy), 10, (0, 255, 0), cv2.FILLED)

    # Mark attendance if conditions are met and not recently marked
    current_time = datetime.now()
    if name != "Unknown" and thumbs_up_detected and confidence > 0.7:
        if name not in attendance_marked or (current_time - attendance_marked[name]).seconds > mark_cooldown:
            if mark_attendance(name):
                attendance_marked[name] = current_time

    # Show info with color coding based on confidence
    color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255) if confidence > 0.5 else (0, 0, 255)
    info_text = f"{name} ({confidence:.2f})"
    if thumbs_up_detected:
        info_text += " - Thumbs Up!"
    
    cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    if handedness_text:
        cv2.putText(frame, f"Hand: {handedness_text}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    # Add confidence indicator
    cv2.rectangle(frame, (10, 70), (110, 80), (100, 100, 100), 1)
    cv2.rectangle(frame, (10, 70), (10 + int(confidence * 100), 80), color, -1)
    
    cv2.imshow("Face + Gesture Attendance", frame)
    
    if cv2.waitKey(1) & 0xFF == ord("z"):
        break

cap.release()
cv2.destroyAllWindows()"""





import cv2
import mediapipe as mp
import numpy as np
import joblib
import csv
import os
from datetime import datetime

# Paths
classifier_path = "practicereco/dataset/face_landmark_classifier.pkl"
attendance_csv = "practicereco/attendance.csv"

# Load classifier
clf = joblib.load(classifier_path)

# MediaPipe models
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Initialize
face_mesh = mp_face.FaceMesh(
    static_image_mode=False, 
    max_num_faces=1, 
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7, 
    min_tracking_confidence=0.7
)

# Create CSV if not exists
if not os.path.exists(attendance_csv):
    with open(attendance_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Time"])

def mark_attendance(name):
    # Check if already marked today
    today = datetime.now().strftime("%Y-%m-%d")
    already_marked = False
    
    try:
        with open(attendance_csv, 'r') as f:
            reader = csv.reader(f)
            next(reader, None)  # Skip header
            for row in reader:
                if len(row) >= 2 and row[0] == name and row[1].startswith(today):
                    already_marked = True
                    break
    except FileNotFoundError:
        pass
    
    if not already_marked:
        with open(attendance_csv, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        print(f"Marked present: {name}")
        return True
    return False

def is_thumbs_up(hand_landmarks, handedness):
    # Get landmark coordinates
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.append([lm.x, lm.y])
    landmarks = np.array(landmarks)
    
    # Thumb landmarks
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]
    
    # Other fingers landmarks
    index_pip = landmarks[6]
    middle_pip = landmarks[10]
    ring_pip = landmarks[14]
    pinky_pip = landmarks[18]
    
    # Determine if it's a left or right hand
    # MediaPipe returns "Left" or "Right" based on the hand's actual side
    is_right_hand = handedness.classification[0].label == "Right"
    
    # Calculate thumb direction vector
    thumb_direction = thumb_tip - thumb_ip
    
    # Calculate thumb angle relative to horizontal
    angle = np.degrees(np.arctan2(thumb_direction[1], thumb_direction[0]))
    
    # For right hand: thumb should point left (negative angle)
    # For left hand: thumb should point right (positive angle)
    if is_right_hand:
        thumb_up = angle < -30  # Thumb pointing left/up for right hand
    else:
        thumb_up = angle > 30   # Thumb pointing right/up for left hand
    
    # Check if other fingers are closed (PIP joints below thumb MCP)
    fingers_closed = (
        index_pip[1] > thumb_mcp[1] and  # Index finger PIP below thumb MCP
        middle_pip[1] > thumb_mcp[1] and # Middle finger PIP below thumb MCP
        ring_pip[1] > thumb_mcp[1] and   # Ring finger PIP below thumb MCP
        pinky_pip[1] > thumb_mcp[1]      # Pinky finger PIP below thumb MCP
    )
    
    return thumb_up and fingers_closed

# Start webcam
cap = cv2.VideoCapture(0)
# Set higher resolution for better detection
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# For tracking attendance marking to avoid multiple marks
attendance_marked = {}
mark_cooldown = 5  # seconds

# For smoothing face recognition results
name_history = []
confidence_history = []
history_length = 5  # Number of frames to average

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    # Flip frame for mirror effect
    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Face recognition
    face_results = face_mesh.process(frame_rgb)
    name = "Unknown"
    confidence = 0
    
    if face_results.multi_face_landmarks:
        for face_landmarks in face_results.multi_face_landmarks:
            landmarks = []
            for lm in face_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            landmarks = np.array(landmarks).reshape(1, -1)
            
            # Get prediction and confidence
            if hasattr(clf, 'predict_proba'):
                probs = clf.predict_proba(landmarks)
                confidence = np.max(probs)
                predicted_name = clf.predict(landmarks)[0]
                
                # Only accept predictions with high confidence
                if confidence > 0.7:
                    name = predicted_name
                else:
                    name = "Unknown"
                    confidence = 0
            else:
                # If no probability method, just use prediction
                name = clf.predict(landmarks)[0]
                confidence = 1.0
            
            # Add to history for smoothing
            name_history.append(name)
            confidence_history.append(confidence)
            
            # Keep only the most recent frames
            if len(name_history) > history_length:
                name_history.pop(0)
                confidence_history.pop(0)
            
            # Use majority voting for name and average for confidence
            if len(name_history) > 0:
                # Get the most common name in history
                unique_names, counts = np.unique(name_history, return_counts=True)
                name = unique_names[np.argmax(counts)]
                
                # Get average confidence for the selected name
                name_confidences = [conf for n, conf in zip(name_history, confidence_history) if n == name]
                confidence = np.mean(name_confidences) if name_confidences else 0
            
            # Only draw landmarks if confidence is high enough
            if confidence > 0.7:
                mp_drawing.draw_landmarks(
                    frame, 
                    face_landmarks, 
                    mp_face.FACEMESH_TESSELATION,
                    None,
                    mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )
    
    # Hand detection
    hand_results = hands.process(frame_rgb)
    thumbs_up_detected = False
    handedness_text = ""
    
    if hand_results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
            handedness = hand_results.multi_handedness[idx]
            handedness_text = handedness.classification[0].label
            
            mp_drawing.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
            
            if is_thumbs_up(hand_landmarks, handedness):
                thumbs_up_detected = True
                # Draw a circle at thumb tip
                h, w, c = frame.shape
                thumb_tip = hand_landmarks.landmark[4]
                cx, cy = int(thumb_tip.x * w), int(thumb_tip.y * h)
                cv2.circle(frame, (cx, cy), 10, (0, 255, 0), cv2.FILLED)
                
                # Debug info for hand detection
                debug_text = f"Hand: {handedness_text}, Thumbs Up: {thumbs_up_detected}"
                cv2.putText(frame, debug_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Mark attendance if conditions are met and not recently marked
    current_time = datetime.now()
    if name != "Unknown" and thumbs_up_detected and confidence > 0.7:
        if name not in attendance_marked or (current_time - attendance_marked[name]).seconds > mark_cooldown:
            if mark_attendance(name):
                attendance_marked[name] = current_time

    # Show info with color coding based on confidence
    color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255) if confidence > 0.5 else (0, 0, 255)
    info_text = f"{name} ({confidence:.2f})"
    if thumbs_up_detected:
        info_text += " - Thumbs Up!"
    
    cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    if handedness_text:
        cv2.putText(frame, f"Hand: {handedness_text}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    # Add confidence indicator
    cv2.rectangle(frame, (10, 70), (110, 80), (100, 100, 100), 1)
    cv2.rectangle(frame, (10, 70), (10 + int(confidence * 100), 80), color, -1)
    
    cv2.imshow("Face + Gesture Attendance", frame)
    
    if cv2.waitKey(1) & 0xFF == ord("z"):
        break

cap.release()
cv2.destroyAllWindows()
