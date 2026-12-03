import cv2
import mediapipe as mp
import time
import random
import csv
from datetime import datetime
import pandas as pd

class AttendanceSystem:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.attendance_file = "attendance.csv"
        self.initialize_attendance_file()
        
        self.current_number = None
        self.last_detection_time = 0
        self.cooldown_time = 2
        self.state = "WAITING_FOR_NUMBER"
        
    def initialize_attendance_file(self):
        # Create CSV file with headers if it doesn't exist
        try:
            with open(self.attendance_file, 'x', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(["ID", "Number", "Timestamp", "Status"])
        except FileExistsError:
            pass  # File already exists, no need to create
    
    def count_fingers(self, landmarks):
        # Simple finger counting
        finger_tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky tips
        finger_pips = [6, 10, 14, 18]  # PIP joints
        
        fingers_up = 0
        
        # Check four fingers
        for tip, pip in zip(finger_tips, finger_pips):
            if landmarks[tip].y < landmarks[pip].y:
                fingers_up += 1
        
        # Check thumb (different logic)
        thumb_tip = 4
        thumb_ip = 3
        if landmarks[thumb_tip].x > landmarks[thumb_ip].x:
            fingers_up += 1
        
        return fingers_up
    
    def is_thumbs_up(self, landmarks):
        # Check if hand is showing thumbs up gesture
        thumb_tip = 4
        thumb_ip = 3
        thumb_mcp = 2
        
        index_tip = 8
        index_pip = 6
        index_mcp = 5
        
        # Thumb should be extended
        thumb_extended = landmarks[thumb_tip].x > landmarks[thumb_ip].x
        
        # Other fingers should be closed
        fingers_closed = True
        for tip, pip in [(12, 10), (16, 14), (20, 18)]:  # Middle, Ring, Pinky
            if landmarks[tip].y < landmarks[pip].y:
                fingers_closed = False
                break
        
        # Index finger should be closed or slightly open
        index_closed = landmarks[index_tip].y > landmarks[index_pip].y
        
        return thumb_extended and fingers_closed and index_closed
    
    def is_ok_sign(self, landmarks):
        # Check if hand is showing OK sign (thumb and index finger touching)
        thumb_tip = 4
        index_tip = 8
        
        # Calculate distance between thumb and index finger tips
        thumb_x, thumb_y = landmarks[thumb_tip].x, landmarks[thumb_tip].y
        index_x, index_y = landmarks[index_tip].x, landmarks[index_tip].y
        
        distance = ((thumb_x - index_x)**2 + (thumb_y - index_y)**2)**0.5
        
        # Other fingers should be extended
        other_fingers_extended = True
        for tip, pip in [(12, 10), (16, 14), (20, 18)]:  # Middle, Ring, Pinky
            if landmarks[tip].y > landmarks[pip].y:
                other_fingers_extended = False
                break
        
        return distance < 0.05 and other_fingers_extended
    
    def process_hands(self, results):
        if not results.multi_hand_landmarks:
            return None, None
        
        total_fingers = 0
        gesture_detected = None
        
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            landmarks = hand_landmarks.landmark
            
            # Check for gestures first
            if self.is_thumbs_up(landmarks):
                gesture_detected = "THUMBS_UP"
            elif self.is_ok_sign(landmarks):
                gesture_detected = "OK_SIGN"
            else:
                # Count fingers if no gesture detected
                finger_count = self.count_fingers(landmarks)
                total_fingers += finger_count
        
        return total_fingers, gesture_detected
    
    def mark_attendance(self, number):
        # Generate random ID
        random_id = random.randint(1000, 9999)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Save to CSV file
        with open(self.attendance_file, 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([random_id, number, timestamp, "Present"])
        
        print(f"Attendance marked! ID: {random_id}, Number: {number}")
        return random_id
    
    def run(self):
        print("Attendance System with Finger Gestures")
        print("======================================")
        print("1. Show fingers (0-10) to enter your number")
        print("2. Show THUMBS UP to confirm and mark attendance")
        print("3. Show OK sign to reset")
        print("4. Press 'q' to quit")
        print()
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
                
            # Flip the frame horizontally for a mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process the frame
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            current_time = time.time()
            number = None
            gesture = None
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw hand landmarks
                    self.mp_drawing.draw_landmarks(
                        frame, 
                        hand_landmarks, 
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style())
                
                # Process hands to detect numbers and gestures
                number, gesture = self.process_hands(results)
                
                if number is not None:
                    self.current_number = number
                    self.last_detection_time = current_time
            
            # Handle gestures
            if gesture == "THUMBS_UP" and self.current_number is not None:
                if current_time - self.last_detection_time > self.cooldown_time:
                    # Mark attendance
                    random_id = self.mark_attendance(self.current_number)
                    
                    # Display confirmation
                    cv2.putText(frame, f"Attendance Marked! ID: {random_id}", (50, 150), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                    
                    cv2.imshow('Attendance System', frame)
                    cv2.waitKey(2000)  # Show confirmation for 2 seconds
                    
                    # Reset
                    self.current_number = None
                    self.state = "WAITING_FOR_NUMBER"
            
            elif gesture == "OK_SIGN":
                # Reset
                self.current_number = None
                self.state = "WAITING_FOR_NUMBER"
                print("Input reset.")
            
            # Display current number
            if self.current_number is not None:
                cv2.putText(frame, f"Your Number: {self.current_number}", (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                
                # Show thumbs up instruction
                cv2.putText(frame, "Show THUMBS UP to confirm", (50, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            else:
                cv2.putText(frame, "Show your number (0-10)", (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Show gesture instructions
            cv2.putText(frame, "THUMBS UP = Confirm, OK = Reset", (10, frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show the frame
            cv2.imshow('Attendance System', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()

# Run the application
if __name__ == "__main__":
    # Install mediapipe if not already installed
    try:
        import mediapipe
    except ImportError:
        print("MediaPipe is not installed. Installing now...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "mediapipe"])
        print("MediaPipe installed successfully.")
    
    # Install pandas if not already installed (for CSV handling)
    try:
        import pandas
    except ImportError:
        print("Pandas is not installed. Installing now...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pandas"])
        print("Pandas installed successfully.")
    
    system = AttendanceSystem()
    system.run()
    
    try:
        
        df = pd.read_csv("attendance.csv")
        print("\nAttendance Record:")
        print("=================")
        print(df.to_string(index=False))
    except:
        print("\nCould not display attendance record. Check attendance.csv file.")