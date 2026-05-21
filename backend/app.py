import sys
import os
import cv2
import numpy as np
import threading
import time
from datetime import datetime
from flask import Flask, jsonify, request, Response
from flask_cors import CORS

# Add backend directory to system path for importing local modules
backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.append(backend_dir)

from database import get_db_connection, log_attendance, log_emotion, add_student
from attendance_engine import FaceTracker, draw_fancy_bbox, count_registered_images, is_attendance_marked_today, get_student_name, invalidate_student_cache

app = Flask(__name__)
CORS(app)

# --- Real-Time Camera Stream Manager ---
class CameraStream:
    def __init__(self):
        self.cap = None
        self.frame = None
        self.is_running = False
        self.lock = threading.Lock()
        self.tracker = FaceTracker()
        
        # Cooldowns and caches
        self.emotion_cooldowns = {}      # roll_number -> timestamp of last log
        self.last_emotion_value = {}      # roll_number -> last detected emotion text
        
        self.recognition_interval = 2.0  # seconds between heavy recognition checks
        self.last_recognition_time = 0.0

    def start(self):
        with self.lock:
            if self.is_running:
                return True
            print("[Flask Video Feed] Initializing camera...")
            
            # Using cv2.CAP_DSHOW prevents Windows backend freeze-ups/deadlocks
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            
            # Fallback if CAP_DSHOW fails or isn't supported by the system camera driver
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(0)
                
            if not self.cap.isOpened():
                print("[Flask Video Feed] Error: Web camera not accessible.")
                return False
                
            # Optimize camera performance for speed and lower processing latency
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            self.is_running = True
            self.thread = threading.Thread(target=self._run_capture_loop, daemon=True)
            self.thread.start()
            return True

    def _run_capture_loop(self):
        # Load Haar Cascade face detector
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
        
        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
                
            current_time = time.time()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # 1. Real-time fast face detection on every frame
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.3,
                minNeighbors=5,
                minSize=(80, 80)
            )
            
            # Update coordinate locations in tracker
            self.tracker.update_boxes(faces)
            reg_count = count_registered_images()
            
            # 2. VGG-Face Matching every 2 seconds
            if (current_time - self.last_recognition_time) >= self.recognition_interval:
                self.last_recognition_time = current_time
                recognition_results = []
                
                if len(faces) > 0 and reg_count > 0:
                    for (x, y, w, h) in faces:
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
                            from deepface import DeepFace
                            # Run face matching
                            dfs = DeepFace.find(
                                img_path=face_crop,
                                db_path=os.path.join(os.path.dirname(backend_dir), 'registered_faces'),
                                model_name='VGG-Face',
                                enforce_detection=False,
                                silent=True
                            )
                            
                            if dfs and len(dfs) > 0 and not dfs[0].empty:
                                best_match = dfs[0].iloc[0]
                                distance = best_match['distance']
                                
                                if distance <= 0.40:
                                    identity_path = best_match['identity'].replace('\\', '/')
                                    roll_number = identity_path.split('/')[-2]
                                    student_name = get_student_name(roll_number)
                                    
                                    # Log Attendance
                                    now = datetime.now()
                                    date_str = now.strftime("%Y-%m-%d")
                                    if not is_attendance_marked_today(roll_number, date_str):
                                        time_str = now.strftime("%I:%M %p")
                                        log_attendance(roll_number, student_name, date_str, time_str)
                                        print(f"[API Stream] Attendance MARKED: {student_name} ({roll_number})")
                                        
                                    # Analyze and Log Emotion (5 min cooldown)
                                    cached_emotion = self.last_emotion_value.get(roll_number, "")
                                    last_log = self.emotion_cooldowns.get(roll_number, 0)
                                    
                                    if (current_time - last_log) >= 300:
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
                                            timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
                                            
                                            log_emotion(roll_number, dominant_emotion, timestamp_str, date_str)
                                            print(f"[API Stream] Emotion LOGGED: {student_name} -> {dominant_emotion}")
                                            
                                            self.emotion_cooldowns[roll_number] = current_time
                                            self.last_emotion_value[roll_number] = dominant_emotion
                                            cached_emotion = dominant_emotion
                                        except Exception as em_err:
                                            print(f"[API Stream] Emotion error: {em_err}")
                                            
                                    recognition_results.append({
                                        'box': (x, y, w, h),
                                        'roll_number': roll_number,
                                        'name': student_name,
                                        'emotion': cached_emotion
                                    })
                        except Exception as ex:
                            print(f"[Recognition Loop Error]: {ex}")
                            
                # Apply matches to trackers
                if len(recognition_results) > 0:
                    self.tracker.update_identities(recognition_results)
            
            # 3. Draw bounding box overlays
            display_frame = frame.copy()
            for face in self.tracker.tracked_faces:
                x, y, w, h = face['box']
                if face['roll_number'] is not None:
                    color = (0, 255, 0) # Green for recognized
                    label = f"{face['name']} ({face['roll_number']})"
                    emotion_text = face['emotion']
                else:
                    color = (255, 0, 0) # Blue for unknown
                    label = "Unknown"
                    emotion_text = ""
                    
                draw_fancy_bbox(display_frame, (x, y, w, h), color, label, emotion_text)
                
            # Draw visual header overlay
            cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 40), (15, 23, 42), -1)
            cv2.putText(display_frame, "Real-time Smart Attendance Dashboard Feed", (15, 25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            
            if reg_count == 0:
                cv2.rectangle(display_frame, (0, display_frame.shape[0] - 25), (display_frame.shape[1], display_frame.shape[0]), (0, 0, 255), -1)
                cv2.putText(display_frame, "WARNING: Run 'backend/capture.py' to register students first.", 
                            (10, display_frame.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            # Thread Lock Context is kept fast and non-blocking
            with self.lock:
                self.frame = display_frame
                
            # Restrict target thread cycle rate to yield system resources smoothly
            time.sleep(0.02)

    def get_frame(self):
        # Read frame safely inside lock, then pass a shallow copy to encode outside of it
        with self.lock:
            if self.frame is None:
                return None
            frame_to_encode = self.frame.copy()
            
        ret, jpeg = cv2.imencode('.jpg', frame_to_encode)
        if not ret:
            return None
        return jpeg.tobytes()

    def stop(self):
        with self.lock:
            self.is_running = False
            if self.cap:
                self.cap.release()
                self.cap = None


# Thread-safe global camera stream accessor
camera_stream = None
camera_lock = threading.Lock()

def get_camera_stream():
    global camera_stream
    with camera_lock:
        if camera_stream is None:
            camera_stream = CameraStream()
            camera_stream.start()
        return camera_stream


# --- API Routes ---

@app.route('/api/status', methods=['GET'])
def get_status():
    """Confirms API status and connection."""
    return jsonify({
        "status": "success",
        "message": "Smart Attendance API is fully active and connecting to database."
    })


@app.route('/api/attendance', methods=['GET'])
def get_attendance():
    """GET /api/attendance?date=YYYY-MM-DD
    Returns a list of all students marked present on that specific date.
    """
    date_param = request.args.get('date')
    if not date_param:
        date_param = datetime.now().strftime("%Y-%m-%d")

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT roll_number, name, time FROM attendance WHERE date = ? ORDER BY time ASC;",
            (date_param,)
        )
        rows = cursor.fetchall()
        result = [dict(row) for row in rows]
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()


@app.route('/api/emotions/live', methods=['GET'])
def get_emotions_live():
    """GET /api/emotions/live
    Returns the latest logged emotion for all active students today.
    """
    today = datetime.now().strftime("%Y-%m-%d")
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            SELECT e.roll_number, s.name, e.emotion, e.timestamp 
            FROM emotions e 
            JOIN students s ON e.roll_number = s.roll_number 
            WHERE e.date = ? 
            AND e.id IN (
                SELECT MAX(id) 
                FROM emotions 
                WHERE date = ? 
                GROUP BY roll_number
            )
            ORDER BY e.timestamp DESC;
        """, (today, today))
        rows = cursor.fetchall()
        result = [dict(row) for row in rows]
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()


@app.route('/api/students', methods=['GET'])
def get_students():
    """GET /api/students
    Returns a list of all registered students in the database.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT roll_number, name, student_class FROM students ORDER BY roll_number ASC;")
        rows = cursor.fetchall()
        result = [dict(row) for row in rows]
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()


@app.route('/api/students/register', methods=['POST'])
def register_student_api():
    """POST /api/students/register
    Registers a student and saves their face image.
    """
    try:
        # 1. Parse request data
        if request.is_json:
            data = request.json
            roll_number = data.get('roll_number', '').strip()
            name = data.get('name', '').strip()
            student_class = data.get('student_class', '').strip()
            image_b64 = data.get('image', '')
            image_file = None
        else:
            roll_number = request.form.get('roll_number', '').strip()
            name = request.form.get('name', '').strip()
            student_class = request.form.get('student_class', '').strip()
            image_b64 = None
            image_file = request.files.get('image')

        if not roll_number or not name or not student_class:
            return jsonify({"status": "error", "message": "Missing required fields (roll_number, name, student_class)."}), 400

        # 2. Process image if provided
        has_image = False
        img_np = None

        if image_b64:
            import base64
            if ',' in image_b64:
                image_b64 = image_b64.split(',')[1]
            img_bytes = base64.b64decode(image_b64)
            img_np = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
            has_image = True
        elif image_file:
            img_np = cv2.imdecode(np.frombuffer(image_file.read(), np.uint8), cv2.IMREAD_COLOR)
            has_image = True

        if has_image and img_np is None:
            return jsonify({"status": "error", "message": "Invalid image file format."}), 400

        # 3. Create target directory
        student_dir = os.path.join(os.path.join(os.path.dirname(backend_dir), 'registered_faces'), roll_number)
        os.makedirs(student_dir, exist_ok=True)

        # 4. Save face crop or full image
        if has_image:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            face_cascade = cv2.CascadeClassifier(cascade_path)
            gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.3,
                minNeighbors=5,
                minSize=(80, 80)
            )

            if len(faces) > 0:
                (x, y, w, h) = faces[0]
                pad_x = int(w * 0.1)
                pad_y = int(h * 0.1)
                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(img_np.shape[1], x + w + pad_x)
                y2 = min(img_np.shape[0], y + h + pad_y)
                face_crop = img_np[y1:y2, x1:x2]
                save_img = face_crop
            else:
                save_img = img_np

            img_path = os.path.join(student_dir, 'face_1.jpg')
            cv2.imwrite(img_path, save_img)
            
            # 5. Clear DeepFace representations cache so it rescans directory
            reg_dir = os.path.join(os.path.dirname(backend_dir), 'registered_faces')
            for f in os.listdir(reg_dir):
                if f.endswith('.pkl') and f.startswith('ds_model_'):
                    try:
                        os.remove(os.path.join(reg_dir, f))
                        print(f"[API Registration] Invalidated DeepFace cache: {f}")
                    except Exception as e:
                        print(f"Error clearing cache file {f}: {e}")

        # 6. Add student to database
        success = add_student(roll_number, name, student_class)
        if not success:
            return jsonify({"status": "error", "message": "Failed to save student details to database."}), 500

        # Invalidate name cache
        invalidate_student_cache(roll_number)

        return jsonify({
            "status": "success",
            "message": f"Student '{name}' registered successfully!"
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/analytics/summary', methods=['GET'])
def get_analytics_summary():
    """GET /api/analytics/summary?date=YYYY-MM-DD
    Computes an aggregate count of today's class emotions to feed frontend charts.
    """
    date_param = request.args.get('date')
    if not date_param:
        date_param = datetime.now().strftime("%Y-%m-%d")

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT emotion, COUNT(*) as count FROM emotions WHERE date = ? GROUP BY emotion;",
            (date_param,)
        )
        rows = cursor.fetchall()
        summary = {row['emotion']: row['count'] for row in rows}
        
        # Pre-fill common emotions with 0 count if they are not yet recorded
        for emotion in ['happy', 'neutral', 'sad', 'surprise', 'angry', 'fear', 'disgust']:
            if emotion not in summary:
                summary[emotion] = 0
                
        return jsonify(summary)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()


# --- MJPEG Live Stream Generator ---

def gen_video_frames():
    stream = get_camera_stream()
    while True:
        frame_bytes = stream.get_frame()
        if frame_bytes is None:
            time.sleep(0.03) # Match loop threshold limits
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03) # Throttles data rate to prevent network congestions


@app.route('/video_feed')
def video_feed():
    """Exposes the live camera feed containing processed tracking overlays."""
    stream = get_camera_stream()
    if not stream.start():
        return "Webcam stream initialization failed. The camera may be in use.", 503
    return Response(gen_video_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    # Start production web server locally
    app.run(host='0.0.0.0', port=5000, debug=False)