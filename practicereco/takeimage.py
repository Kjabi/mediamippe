import cv2
import mediapipe as mp
import numpy as np
import os

# Initialize MediaPipe Face Mesh
mp_face = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# Folder to save landmarks
dataset_folder = "/Users/abisheek/Documents/my_python_projects/mediamippe/practicereco/dataset"
os.makedirs(dataset_folder, exist_ok=True)

# Start capturing from webcam
cap = cv2.VideoCapture(0)
person_name = input("Enter person's name: ")

with mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.7) as face_mesh:

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert the frame to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Convert 468 landmarks to a flat list
                landmarks = []
                for lm in face_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                # Save each frame's landmarks as a .npy file
                npy_path = os.path.join(dataset_folder, f"{person_name}_{count}.npy")
                np.save(npy_path, np.array(landmarks))
                count += 1

                # Draw landmarks on the frame for visualization
                mp_drawing.draw_landmarks(frame, face_landmarks, mp_face.FACEMESH_TESSELATION)

        # Display the frame
        cv2.imshow("Capture Face Landmarks", frame)

        # Stop if 'z' is pressed or 100 frames are captured
        if cv2.waitKey(1) & 0xFF == ord("z") or count >= 100:
            break

                                                                
cap.release()
cv2.destroyAllWindows()
print(f"Saved {count} landmark samples for {person_name}")
