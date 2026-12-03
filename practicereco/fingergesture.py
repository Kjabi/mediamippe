import cv2
import mediapipe as mp
import time
import numpy as np

class DualHandFingerInput:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,  # Detect up to 2 hands
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.first_digit = None
        self.second_digit = None
        self.last_detection_time = 0
        self.input_timeout = 10  # seconds
        self.cooldown_period = 2  # seconds delay after first digit
        self.state = "WAITING_FOR_FIRST_DIGIT"
        self.current_detection = 0
        self.first_digit_time = 0
        self.stable_count = 0
        self.stable_threshold = 10  # Need consistent detection
        
    def count_fingers_single_hand(self, landmarks, handedness):
        # Count fingers for a single hand (0-5)
        finger_tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky tips
        finger_mcp = [5, 9, 13, 17]    # Corresponding MCP joints
        
        # Thumb specific points
        thumb_tip = 4
        thumb_ip = 3
        
        fingers_up = []
        
        # Check thumb (different logic for left/right hand)
        if handedness == "Right":  # Right hand thumb
            if landmarks[thumb_tip].x > landmarks[thumb_ip].x:
                fingers_up.append(1)
            else:
                fingers_up.append(0)
        else:  # Left hand thumb
            if landmarks[thumb_tip].x < landmarks[thumb_ip].x:
                fingers_up.append(1)
            else:
                fingers_up.append(0)
        
        # Check other four fingers
        for tip, mcp in zip(finger_tips, finger_mcp):
            # Finger is up if tip is higher than mcp (for vertical hand)
            if landmarks[tip].y < landmarks[mcp].y:
                fingers_up.append(1)
            else:
                fingers_up.append(0)
        
        return sum(fingers_up)
    
    def count_fingers_both_hands(self, results):
        # Count fingers from both hands (0-10)
        total_fingers = 0
        hand_info = []
        
        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Get handedness (left or right)
                handedness = results.multi_handedness[idx].classification[0].label
                
                # Count fingers for this hand
                finger_count = self.count_fingers_single_hand(hand_landmarks.landmark, handedness)
                
                # Right hand is 0-5, left hand is 6-10
                if handedness == "Right":
                    total_fingers += finger_count
                else:  # Left hand
                    total_fingers += (finger_count + 5)  # 6-10
                
                hand_info.append({
                    "landmarks": hand_landmarks,
                    "handedness": handedness,
                    "count": finger_count
                })
        
        return total_fingers, hand_info
    
    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        current_time = time.time()
        
        finger_count = 0
        hands_detected = False
        
        if results.multi_hand_landmarks:
            # Count fingers from both hands (0-10)
            finger_count, hand_info = self.count_fingers_both_hands(results)
            hands_detected = True
            
            # Draw hand landmarks and info
            for info in hand_info:
                # Draw landmarks
                self.mp_drawing.draw_landmarks(
                    frame, 
                    info["landmarks"], 
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style())
                
                # Draw handedness and count
                h, w, _ = frame.shape
                if info["handedness"] == "Right":
                    position = (10, h - 30)
                else:
                    position = (w - 150, h - 30)
                
                cv2.putText(frame, f"{info['handedness']}: {info['count']} fingers", 
                           position, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # State machine logic
        if self.state == "WAITING_FOR_FIRST_DIGIT":
            if hands_detected and finger_count >= 0:
                self.stable_count += 1
                if self.stable_count >= self.stable_threshold:
                    self.first_digit = finger_count
                    self.last_detection_time = current_time
                    self.first_digit_time = current_time
                    self.state = "COOLDOWN_PERIOD"
                    self.stable_count = 0
                    print(f"First digit: {self.first_digit}")
                    print("2-second cooldown before accepting second digit...")
            else:
                self.stable_count = 0
                
        elif self.state == "COOLDOWN_PERIOD":
            # Wait for 2 seconds before accepting second digit
            if current_time - self.first_digit_time > self.cooldown_period:
                self.state = "WAITING_FOR_SECOND_DIGIT"
                self.last_detection_time = current_time
                print("Ready for second digit!")
                
        elif self.state == "WAITING_FOR_SECOND_DIGIT":
            # Check if we have a different second digit
            if hands_detected and finger_count >= 0 and finger_count != self.first_digit:
                self.stable_count += 1
                if self.stable_count >= self.stable_threshold:
                    self.second_digit = finger_count
                    self.state = "COMPLETE"
                    return self.first_digit * 10 + self.second_digit
            else:
                self.stable_count = 0
                
            # Check for timeout
            if current_time - self.last_detection_time > self.input_timeout:
                self.state = "COMPLETE"
                return self.first_digit
                
        return None
    
    def reset(self):
        self.first_digit = None
        self.second_digit = None
        self.last_detection_time = 0
        self.state = "WAITING_FOR_FIRST_DIGIT"
        self.current_detection = 0
        self.first_digit_time = 0
        self.stable_count = 0
        
    def run(self):
        print("Starting Dual Hand Finger Input System (0-10)...")
        print("Right hand: 0-5 fingers (0-5)")
        print("Left hand: 0-5 fingers (6-10 when combined with right hand)")
        print("Show your first digit (0-10)")
        print("After 2 seconds, you can show the second digit")
        print("You have 10 seconds to show the second digit")
        print("Press 'q' to quit early")
        print("Press 'r' to reset input")
        print("Make sure your palms are facing the camera for best results")
        
        result = None
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
                
            # Flip the frame horizontally for a mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process the frame
            if self.state != "COMPLETE":
                result = self.process_frame(frame)
            
            # Display information based on state
            if self.state == "WAITING_FOR_FIRST_DIGIT":
                status_text = "Show first digit (0-10)"
                color = (0, 0, 255)  # Red
            elif self.state == "COOLDOWN_PERIOD":
                cooldown_remaining = self.cooldown_period - (time.time() - self.first_digit_time)
                status_text = f"Cooldown: {max(0, cooldown_remaining):.1f}s"
                color = (0, 165, 255)  # Orange
            elif self.state == "WAITING_FOR_SECOND_DIGIT":
                time_remaining = self.input_timeout - (time.time() - self.last_detection_time)
                status_text = f"Show second digit: {max(0, time_remaining):.1f}s remaining"
                color = (0, 165, 255)  # Orange
            else:  # COMPLETE
                status_text = f"Final number: {result}"
                color = (0, 255, 0)  # Green
            
            # Display the current detection on the frame
            cv2.putText(frame, f"Detected: {self.current_detection}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display the current state
            cv2.putText(frame, status_text, (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            # Display the first digit if captured
            if self.first_digit is not None:
                cv2.putText(frame, f"First digit: {self.first_digit}", (10, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            # Show the frame
            cv2.imshow('Dual Hand Finger Input (0-10)', frame)
            
            # If we have a result, wait a moment then break
            if self.state == "COMPLETE":
                cv2.waitKey(1000)  # Show the result for 1 second
                break
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):  # Quit
                break
            elif key == ord('r'):  # Reset
                self.reset()
                print("Input reset. Show first digit again.")
                
        self.cap.release()
        cv2.destroyAllWindows()
        
        if result is None and self.first_digit is not None:
            result = self.first_digit
            
        return result if result is not None else 0

# Simple version for quick testing
class SimpleDualHandInput(DualHandFingerInput):
    def count_fingers_simple(self, landmarks):
        # Simple finger counting - just check if fingertips are above knuckles
        finger_tips = [4, 8, 12, 16, 20]  # All finger tips
        finger_pips = [2, 6, 10, 14, 18]  # PIP joints (knuckles)
        
        fingers_up = 0
        
        for tip, pip in zip(finger_tips, finger_pips):
            if landmarks[tip].y < landmarks[pip].y:  # Tip is above pip
                fingers_up += 1
        
        return fingers_up
    
    def count_fingers_both_hands(self, results):
        # Count fingers from both hands (0-10)
        total_fingers = 0
        hand_info = []
        
        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Get handedness (left or right)
                handedness = results.multi_handedness[idx].classification[0].label
                
                # Count fingers for this hand
                finger_count = self.count_fingers_simple(hand_landmarks.landmark)
                
                # Right hand is 0-5, left hand is 6-10
                if handedness == "Right":
                    total_fingers += finger_count
                else:  # Left hand
                    total_fingers += (finger_count + 5)  # 6-10
                
                hand_info.append({
                    "landmarks": hand_landmarks,
                    "handedness": handedness,
                    "count": finger_count
                })
        
        return total_fingers, hand_info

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
    
    print("Choose finger counting method:")
    print("1. Advanced method (default)")
    print("2. Simple method")
    
    choice = input("Enter choice (1 or 2, default is 1): ").strip()
    
    if choice == "2":
        finger_input = SimpleDualHandInput()
        print("Using simple finger counting method...")
    else:
        finger_input = DualHandFingerInput()
        print("Using advanced finger counting method...")
    
    result = finger_input.run()
    print(f"Your input number is: {result}")



