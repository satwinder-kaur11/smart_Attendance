import os
import cv2
import time
from database import add_student, initialize_db

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTERED_FACES_DIR = os.path.join(BASE_DIR, 'registered_faces')

def register_student():
    # Prompt student details
    print("=== Student Face Registration ===")
    roll_number = input("Enter Roll Number: ").strip()
    if not roll_number:
        print("Error: Roll number cannot be empty.")
        return
    
    name = input("Enter Student Full Name: ").strip()
    if not name:
        print("Error: Name cannot be empty.")
        return
    
    student_class = input("Enter Student Class/Section: ").strip()
    if not student_class:
        print("Error: Class/Section cannot be empty.")
        return

    # Check/Create directories
    student_dir = os.path.join(REGISTERED_FACES_DIR, roll_number)
    os.makedirs(student_dir, exist_ok=True)

    # Initialize Haar Cascade Face Detector
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print("Error: Could not load Haar Cascade face detector.")
        return

    # Initialize Webcam
    print("\nInitializing webcam... Please look at the camera.")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        return

    captured_count = 0
    max_captures = 5
    last_capture_time = time.time()
    cooldown_seconds = 1.2  # Time delay between captures to ensure they are distinct
    
    # Text configuration
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    text_color = (0, 255, 0)      # Green
    warning_color = (0, 0, 255)   # Red
    info_color = (255, 255, 0)    # Cyan/Yellow
    line_type = 2

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame from webcam.")
            break

        # Create a display copy to draw overlays on
        display_frame = frame.copy()
        h, w, _ = frame.shape

        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(100, 100)
        )

        current_time = time.time()
        time_elapsed = current_time - last_capture_time

        # Status text variables
        status_msg = "No Face Detected"
        status_color = warning_color

        if len(faces) == 0:
            status_msg = "No Face Detected"
            status_color = warning_color
        elif len(faces) > 1:
            status_msg = "Multiple Faces Detected - Keep only ONE face in frame"
            status_color = warning_color
            # Draw rectangles around all faces in red to show issue
            for (x, y, w_face, h_face) in faces:
                cv2.rectangle(display_frame, (x, y), (x + w_face, y + h_face), warning_color, 2)
        else:
            # Exactly one face detected
            status_msg = "Face Detected"
            status_color = text_color
            (x, y, w_face, h_face) = faces[0]
            
            # Draw a bounding box around the detected face
            cv2.rectangle(display_frame, (x, y), (x + w_face, y + h_face), text_color, 2)

            # Auto capture logic with cooldown
            if time_elapsed >= cooldown_seconds:
                captured_count += 1
                last_capture_time = current_time
                
                # Crop face and save
                # Add a small padding if possible
                pad_x = int(w_face * 0.1)
                pad_y = int(h_face * 0.1)
                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(w, x + w_face + pad_x)
                y2 = min(h, y + h_face + pad_y)
                
                face_crop = frame[y1:y2, x1:x2]
                
                # Save crop
                img_name = f"face_{captured_count}.jpg"
                img_path = os.path.join(student_dir, img_name)
                cv2.imwrite(img_path, face_crop)
                print(f"Captured and saved face {captured_count}/{max_captures} at {img_path}")

        # Text overlays on display window
        # 1. Registration Header
        cv2.putText(display_frame, f"Registering: {name} ({roll_number})", (20, 30), font, font_scale, info_color, line_type)
        
        # 2. Capture progress
        progress_text = f"Captured {captured_count}/{max_captures}"
        cv2.putText(display_frame, progress_text, (20, 60), font, font_scale + 0.1, text_color if captured_count > 0 else info_color, 2)

        # 3. Detection status
        cv2.putText(display_frame, f"Status: {status_msg}", (20, 90), font, font_scale, status_color, line_type)

        # 4. Instructions
        cv2.putText(display_frame, "Instructions: Keep face steady. Press 'q' to Cancel.", (20, h - 20), font, 0.6, (255, 255, 255), 1)

        # Draw a visual flash or notification when a capture happens
        if time_elapsed < 0.2 and captured_count > 0:
            # Draw a green screen border to signify capturing
            cv2.rectangle(display_frame, (0, 0), (w, h), (0, 255, 0), 10)
            cv2.putText(display_frame, "CAPTURED!", (w // 2 - 80, h // 2), font, 1.2, (0, 255, 0), 3)

        # Display the frame
        cv2.imshow("Face Registration", display_frame)

        # Break loop if we captured 5 frames
        if captured_count >= max_captures:
            print("\nRegistration photos captured successfully!")
            break

        # Press 'q' on keyboard to exit/cancel
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nRegistration cancelled by user.")
            cap.release()
            cv2.destroyAllWindows()
            return

    # Release webcam and close OpenCV windows
    cap.release()
    cv2.destroyAllWindows()

    # Save student metadata to SQLite database
    print(f"Saving student details to database: {name} ({roll_number})...")
    success = add_student(roll_number, name, student_class)
    if success:
        print("Student registration completed successfully!")
    else:
        print("Error: Could not save student details to the database.")

if __name__ == '__main__':
    # Initialize the database first to ensure tables exist
    initialize_db()
    register_student()
