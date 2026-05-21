import os
import sqlite3

# Define relative path for the database file
DB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'database')
DB_PATH = os.path.join(DB_DIR, 'classroom.db')

def get_db_connection():
    """Establishes connection to the SQLite database and returns the connection object.
    Enforces foreign keys check constraint.
    """
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    # Enable foreign keys
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.row_factory = sqlite3.Row
    return conn

def initialize_db():
    """Initializes the database by creating all the required tables if they don't exist."""
    print(f"Initializing database at: {DB_PATH}")
    conn = get_db_connection()
    cursor = conn.cursor()

    # Create students table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS students (
        roll_number TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        student_class TEXT NOT NULL
    );
    """)

    # Create attendance table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        roll_number TEXT NOT NULL,
        name TEXT NOT NULL,
        date TEXT NOT NULL,
        time TEXT NOT NULL,
        FOREIGN KEY(roll_number) REFERENCES students(roll_number)
    );
    """)

    # Create emotions table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS emotions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        roll_number TEXT NOT NULL,
        emotion TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        date TEXT NOT NULL,
        FOREIGN KEY(roll_number) REFERENCES students(roll_number)
    );
    """)

    conn.commit()
    conn.close()
    print("Database tables initialized successfully.")

def add_student(roll_number, name, student_class):
    """Adds a new student to the database or updates their details if they already exist."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT OR REPLACE INTO students (roll_number, name, student_class) VALUES (?, ?, ?);",
            (roll_number, name, student_class)
        )
        conn.commit()
        return True
    except sqlite3.Error as e:
        print(f"Error adding student: {e}")
        return False
    finally:
        conn.close()

def get_student(roll_number):
    """Retrieves a student record from the database by roll number."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM students WHERE roll_number = ?;", (roll_number,))
    row = cursor.fetchone()
    conn.close()
    return row

def log_attendance(roll_number, name, date_str, time_str):
    """Logs student attendance to the database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO attendance (roll_number, name, date, time) VALUES (?, ?, ?, ?);",
            (roll_number, name, date_str, time_str)
        )
        conn.commit()
        return True
    except sqlite3.Error as e:
        print(f"Error logging attendance: {e}")
        return False
    finally:
        conn.close()

def log_emotion(roll_number, emotion, timestamp_str, date_str):
    """Logs captured emotion for a student."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO emotions (roll_number, emotion, timestamp, date) VALUES (?, ?, ?, ?);",
            (roll_number, emotion, timestamp_str, date_str)
        )
        conn.commit()
        return True
    except sqlite3.Error as e:
        print(f"Error logging emotion: {e}")
        return False
    finally:
        conn.close()

if __name__ == '__main__':
    initialize_db()
