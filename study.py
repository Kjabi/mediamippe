import numpy as np
import cv2
import mediapipe as mp

# Pull out the tools
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Turn on the Hands model
hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Turn on the webcam
cap = cv2.VideoCapture(0)

# 1. CREATE A CANVAS TO DRAW ON
# We'll create an image (a numpy array) filled with zeros (black) that's the same size as our camera feed.
# We need to get the frame width and height first.
ret, first_frame = cap.read()
if not ret:
    print("Failed to get camera frame. Exiting.")
    exit()
height, width, _ = first_frame.shape
canvas = np.zeros((height, width, 3), dtype=np.uint8) # This is our black canvas

# Start the camera loop
while cap.isOpened():
    success, image = cap.read()
    if not success:
        continue

    # Flip the image for a mirror effect (feels more natural)
    image = cv2.flip(image, 1)
    # Also flip our canvas so it matches the video
    canvas = cv2.flip(canvas, 1)
    
    # MediaPipe processing
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    
    # 2. GET THE FINGER POSITION
    # Reset the finger position for this frame
    index_finger_tip = None
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the hand landmarks on the camera image (optional)
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Get the coordinates for the index finger tip (Landmark 8)
            # The coordinates are given as decimals between 0 and 1 (relative to the image size).
            # We need to convert them to actual pixel coordinates.
            landmark = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            x_px = int(landmark.x * width)   # Convert from ratio to pixel X
            y_px = int(landmark.y * height)  # Convert from ratio to pixel Y
            index_finger_tip = (x_px, y_px)  # This is now a position like (320, 180)

    # 3. DRAW ON THE CANVAS
    # If we found a finger tip this frame, draw a circle there on the canvas.
    if index_finger_tip:
        # cv2.circle(where_to_draw, center_position, radius, color (BGR), thickness)
        cv2.circle(canvas, index_finger_tip, 10, (0, 255, 0), -1) # Draw a green circle

    # 4. COMBINE THE CAMERA IMAGE AND THE CANVAS
    # Let's overlay the canvas onto the camera image so we can see ourselves drawing.
    # We can use 'cv2.add' which combines the two images.
    combined_image = cv2.add(image, canvas)
    
    # Show the final combined image
    cv2.imshow('Finger Paint App', combined_image)

    # 5. ADD A WAY TO ERASE (press 'c' to clear)
    key = cv2.waitKey(5) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'): # If the 'c' key is pressed
        canvas = np.zeros((height, width, 3), dtype=np.uint8) # Reset canvas to black

# Clean up
cap.release()
cv2.destroyAllWindows()
#Velammal College of Engineering and Technology