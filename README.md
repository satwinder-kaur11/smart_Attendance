# Smart Attendance System

An automated, facial-recognition-based attendance management system built with Python, Flask, and DeepFace.

## 🚀 Features
* **Real-time Face Capture:** Detects and captures user faces via OpenCV.
* **Deep Recognition:** High-accuracy facial verification using DeepFace and TensorFlow/Keras.
* **Database Management:** Structurally logs user check-ins and details.
* **Web Dashboard:** Clean frontend interface to view dynamically generated attendance reports.
* **Automated PDF Export:** Generates timestamped daily attendance reports.

## 🛠️ Tech Stack
* **Backend:** Flask, Flask-CORS
* **Computer Vision / AI:** OpenCV (`cv2`), DeepFace, TF-Keras
* **Data Processing:** Pandas, NumPy
* **Visualization & Reports:** Matplotlib, Pillow

## 📦 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/satwinder-kaur11/smart_Attendance.git](https://github.com/satwinder-kaur11/smart_Attendance.git)
   cd smart_Attendance

 command 1--  Create and activate a virtual environment:
   python -m venv .venv
   # On Windows:
   .\venv\Scripts\Activate.ps1
command 2 Install dependencies:
    pip install -r requirements.txt
command 3 Run the application:
    python backend/app.py

Project Structure
backend/ - Flask API servers, capturing scripts, and database engines.

frontend/ - UI files (index.html, dashboard.html, style.css).

database/ - Storage for user registration logs (classroom.db).

reports/ - Generated PDF attendance rosters.
