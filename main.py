import cv2
import mediapipe as mp
import time
from datetime import datetime
import os

# --------- Configuration ---------
WEBCAM_INDEX = 0
MIN_DETECTION_CONFIDENCE = 0.5  # 0.0 - 1.0
MODEL_SELECTION = 0  # 0 -> full range, 1 -> short range (for closer faces)
SAVE_DIR = "snapshots"
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------------------------

mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

def format_confidence(score: float) -> str:
    return f"{int(score * 100)}%"

def main():
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print(f"ERROR: Cannot open webcam (index={WEBCAM_INDEX}).")
        return

    # For FPS calculation
    prev_time = 0.0

    # Initialize MediaPipe FaceDetection
    with mp_face_detection.FaceDetection(
        model_selection=MODEL_SELECTION,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE
    ) as face_detection:

        print("Starting webcam face detection. Press 'q' to quit, 's' to save snapshot.")
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to read frame from webcam.")
                break

            # Flip horizontally for natural (mirror) view (optional)
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Process with MediaPipe
            results = face_detection.process(rgb_frame)

            # Draw detections
            if results.detections:
                for detection in results.detections:
                    # Draw bounding box + keypoints using the built-in drawing helper
                    mp_drawing.draw_detection(frame, detection)

                    # detection.location_data has relative bounding box coordinates
                    # show confidence score near the box
                    score = detection.score[0] if detection.score else 0.0
                    bboxC = detection.location_data.relative_bounding_box
                    h, w, _ = frame.shape
                    x_px = int(bboxC.xmin * w)
                    y_px = int(bboxC.ymin * h) - 10
                    if y_px < 10:
                        y_px = int(bboxC.ymin * h) + 10
                    cv2.putText(frame, format_confidence(score),
                                (x_px, y_px),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Calculate and show FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if prev_time else 0.0
            prev_time = curr_time
            cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            # Show frame
            cv2.imshow("MediaPipe Face Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('z'):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(SAVE_DIR, f"snapshot_{ts}.png")
                cv2.imwrite(filename, frame)
                print(f"Saved snapshot: {filename}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
