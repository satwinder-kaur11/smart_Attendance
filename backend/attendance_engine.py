import os
import cv2
import time
import numpy as np
from datetime import datetime
from deepface import DeepFace

# Import database helper functions
from database import get_db_connection, log_attendance, log_emotion, get_student, initialize_db

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTERED_FACES_DIR = os.path.join(BASE_DIR, 'registered_faces')

class FaceTracker:
    def __init__(self):
        # List of tracked faces: 
        # {'roll_number': str or None, 'name': str, 'box': (x,y,w,h), 'emotion': str, 'last_seen': float}
        self.tracked_faces = []

    def update_boxes(self, current_boxes):
        """Updates the tracking coordinates of the face bounding boxes using spatial proximity.
        This allows real-time rendering of boxes without running heavy DL models on every frame.
        """
        updated_faces = []
        current_time = time.time()

        for (x, y, w, h) in current_boxes:
            center_current = (x + w / 2, y + h / 2)
            best_match = None
            min_dist = float('inf')

            for tf in self.tracked_faces:
                tx, ty, tw, th = tf['box']
                center_tracked = (tx + tw / 2, ty + th / 2)
                dist = np.sqrt((center_current[0] - center_tracked[0])**2 + (center_current[1] - center_tracked[1])**2)

                if dist < min_dist:
                    min_dist = dist
                    best_match = tf

            # Bounding box scale-dependent threshold for matching
            max_allowable_dist = max(w, h) * 1.1
            if best_match and min_dist < max_allowable_dist:
                # Update location, keep previous identity
                updated_faces.append({
                    'roll_number': best_match['roll_number'],
                    'name': best_match['name'],
                    'box': (x, y, w, h),
                    'emotion': best_match['emotion'],
                    'last_seen': current_time
                })
            else:
                # New face in the frame
                updated_faces.append({
                    'roll_number': None,
                    'name': 'Unknown',
                    'box': (x, y, w, h),
                    'emotion': '',
                    'last_seen': current_time
                })

        self.tracked_faces = updated_faces

    def update_identities(self, recognition_results):
        """Merges heavy recognition results into the active tracked boxes."""
        for res in recognition_results:
            rx, ry, rw, rh = res['box']
            r_center = (rx + rw / 2, ry + rh / 2)

            best_tf = None
            min_dist = float('inf')
            for tf in self.tracked_faces:
                tx, ty, tw, th = tf['box']
                t_center = (tx + tw / 2, ty + th / 2)
                dist = np.sqrt((r_center[0] - t_center[0])**2 + (r_center[1] - t_center[1])**2)
                if dist < min_dist:
                    min_dist = dist
                    best_tf = tf

            # Ensure we are updating the correct tracking box
            if best_tf and min_dist < max(rw, rh) * 0.8:
                best_tf['roll_number'] = res['roll_number']
                best_tf['name'] = res['name']
                best_tf['emotion'] = res['emotion']


def draw_fancy_bbox(img, box, color, label, emotion="", thickness=2, r=10, d=15):
    """Draws a premium corner-bracket style bounding box with floating details."""
    x, y, w, h = box
    
    # 1. Draw subtle background face bounding box
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 1)
    
    # Top Left Corner
    cv2.line(img, (x, y), (x + d, y), color, thickness)
    cv2.line(img, (x, y), (x, y + d), color, thickness)
    
    # Top Right Corner
    cv2.line(img, (x + w, y), (x + w - d, y), color, thickness)
    cv2.line(img, (x + w, y), (x + w, y + d), color, thickness)
    
    # Bottom Left Corner
    cv2.line(img, (x, y + h), (x + d, y + h), color, thickness)
    cv2.line(img, (x, y + h), (x, y + h - d), color, thickness)
    
    # Bottom Right Corner
    cv2.line(img, (x + w, y + h), (x + w - d, y + h), color, thickness)
    cv2.line(img, (x + w, y + h), (x + w, y + h - d), color, thickness)

    # 2. Draw labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Render Name Label
    cv2.putText(img, label, (x, y - 10), font, 0.6, color, 2)
    
    # Render Emotion Label (if present)
    if emotion:
        cv2.putText(img, f"Mood: {emotion}", (x, y + h + 22), font, 0.55, (255, 255, 0), 2)


# Local cache for student names to reduce DB lookups
student_name_cache = {}

def get_student_name(roll_number):
    if roll_number in student_name_cache:
        return student_name_cache[roll_number]
    
    row = get_student(roll_number)
    if row:
        name = row['name']
        student_name_cache[roll_number] = name
        return name
    return "Registered Face"

def invalidate_student_cache(roll_number):
    if roll_number in student_name_cache:
        del student_name_cache[roll_number]


def is_attendance_marked_today(roll_number, date_str):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT 1 FROM attendance WHERE roll_number = ? AND date = ? LIMIT 1;",
        (roll_number, date_str)
    )
    row = cursor.fetchone()
    conn.close()
    return row is not None


def count_registered_images():
    if not os.path.exists(REGISTERED_FACES_DIR):
        return 0
    count = 0
    for root, dirs, files in os.walk(REGISTERED_FACES_DIR):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                count += 1
    return count


def run_attendance_engine():
    # Ensure database is initialized
    initialize_db()

    print("=========================================")
    print("      Smart Attendance Tracking AI       ")
    print("=========================================")
    print("Preparing face models (VGG-Face)...")
    
    # Load Haar Cascade
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print("Error: Could not load Haar Cascade XML face detector.")
        return

    # Trackers and Cooldowns
    tracker = FaceTracker()
    emotion_cooldowns = {}      # roll_number -> timestamp of last log
    last_emotion_value = {}      # roll_number -> last detected emotion text
    
    # Timing constraints
    recognition_interval = 2.0  # seconds between heavy recognition checks
    last_recognition_time = 0.0

    print("Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access system webcam.")
        return

    # Warmup frame read
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not retrieve camera feed.")
        return

    print("AI Engine active. Press 'q' inside the webcam window to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. Fast Face Detection on every frame (OpenCV Cascade)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(80, 80)
        )

        # Update spatial tracking bounding box locations
        tracker.update_boxes(faces)

        # Check registered images status
        reg_count = count_registered_images()

        # 2. Trigger DeepFace Recognition (VGG-Face) every 2 seconds
        if (current_time - last_recognition_time) >= recognition_interval:
            last_recognition_time = current_time
            recognition_results = []

            # Only run matching if faces exist in frame and students are registered
            if len(faces) > 0 and reg_count > 0:
                for (x, y, w, h) in faces:
                    # Pad crop to helper extraction
                    pad_x = int(w * 0.05)
                    pad_y = int(h * 0.05)
                    x1 = max(0, x - pad_x)
                    y1 = max(0, y - pad_y)
                    x2 = min(frame.shape[1], x + w + pad_x)
                    y2 = min(frame.shape[0], y + h + pad_y)
                    
                    face_crop = frame[y1:y2, x1:x2]
                    if face_crop.size == 0:
                        continue

                    try:
                        # Find matches using VGG-Face
                        dfs = DeepFace.find(
                            img_path=face_crop,
                            db_path=REGISTERED_FACES_DIR,
                            model_name='VGG-Face',
                            enforce_detection=False,
                            silent=True
                        )

                        # Check if a match occurred
                        if dfs and len(dfs) > 0 and not dfs[0].empty:
                            best_match = dfs[0].iloc[0]
                            distance = best_match['distance']

                            # VGG-Face Cosine distance default threshold is ~0.40
                            if distance <= 0.40:
                                identity_path = best_match['identity'].replace('\\', '/')
                                roll_number = identity_path.split('/')[-2]
                                student_name = get_student_name(roll_number)

                                # Attendance logger check
                                now = datetime.now()
                                date_str = now.strftime("%Y-%m-%d")
                                if not is_attendance_marked_today(roll_number, date_str):
                                    time_str = now.strftime("%I:%M %p")
                                    log_attendance(roll_number, student_name, date_str, time_str)
                                    print(f"[{time_str}] Attendance MARKED: {student_name} ({roll_number})")

                                # Emotion Analysis & Cooldown logic
                                cached_emotion = last_emotion_value.get(roll_number, "")
                                last_log = emotion_cooldowns.get(roll_number, 0)

                                if (current_time - last_log) >= 300:  # 5-minute cooldown (300 seconds)
                                    try:
                                        analysis = DeepFace.analyze(
                                            img_path=face_crop,
                                            actions=['emotion'],
                                            enforce_detection=False,
                                            silent=True
                                        )
                                        if isinstance(analysis, list):
                                            analysis = analysis[0]

                                        dominant_emotion = analysis['dominant_emotion']
                                        
                                        # Log emotion
                                        timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
                                        log_emotion(roll_number, dominant_emotion, timestamp_str, date_str)
                                        print(f"[{now.strftime('%H:%M:%S')}] Emotion LOGGED: {student_name} -> {dominant_emotion}")

                                        # Update cooldown dictionaries
                                        emotion_cooldowns[roll_number] = current_time
                                        last_emotion_value[roll_number] = dominant_emotion
                                        cached_emotion = dominant_emotion
                                    except Exception as ex:
                                        print(f"Emotion extraction error: {ex}")

                                recognition_results.append({
                                    'box': (x, y, w, h),
                                    'roll_number': roll_number,
                                    'name': student_name,
                                    'emotion': cached_emotion
                                })
                                continue

                    except Exception as df_err:
                        # DeepFace library handling, continue scanning other faces
                        pass

            # Sync recognition results back to active tracker list
            if len(recognition_results) > 0:
                tracker.update_identities(recognition_results)

        # 3. Draw Bounding Boxes and UI Overlays
        for face in tracker.tracked_faces:
            x, y, w, h = face['box']
            if face['roll_number'] is not None:
                # Recognized Student -> Green Box
                color = (0, 255, 0)
                label = f"{face['name']} ({face['roll_number']})"
                emotion_text = face['emotion']
            else:
                # Unrecognized face -> Blue Box
                color = (255, 0, 0)
                label = "Unknown"
                emotion_text = ""

            draw_fancy_bbox(frame, (x, y, w, h), color, label, emotion_text)

        # Header status display
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), (15, 23, 42), -1)
        cv2.putText(frame, "Smart Attendance System - Real-time AI Tracking", (15, 28), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Display registered status warning
        if reg_count == 0:
            cv2.rectangle(frame, (0, frame.shape[0] - 30), (frame.shape[1], frame.shape[0]), (0, 0, 255), -1)
            cv2.putText(frame, "WARNING: No students registered. Run 'backend/capture.py' first.", 
                        (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Display window
        cv2.imshow("Smart Attendance Tracker", frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Attendance AI Tracking Engine closed.")

if __name__ == '__main__':
    run_attendance_engine()
