import os
import sys
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from datetime import datetime

# Add backend directory to system path
backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.append(backend_dir)

from database import get_db_connection, initialize_db

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

def generate_pdf_report(date_str):
    """Generates a professional multi-page PDF summary and student breakdown report for a given date.
    Saves the output to reports/report_YYYY-MM-DD.pdf.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    pdf_path = os.path.join(REPORTS_DIR, f"report_{date_str}.pdf")
    
    # Establish connection
    conn = get_db_connection()
    
    try:
        # 1. Fetch Students
        df_students = pd.read_sql_query("SELECT roll_number, name, student_class FROM students;", conn)
        
        # 2. Fetch Attendance for target date
        df_attendance = pd.read_sql_query(
            "SELECT roll_number, name, time FROM attendance WHERE date = ?;", 
            conn, 
            params=(date_str,)
        )
        
        # 3. Fetch Emotions for target date
        df_emotions = pd.read_sql_query(
            "SELECT roll_number, emotion FROM emotions WHERE date = ?;", 
            conn, 
            params=(date_str,)
        )
        
    except Exception as db_err:
        print(f"Error reading database: {db_err}")
        conn.close()
        return False
    finally:
        conn.close()

    # --- Calculations ---
    total_registered = len(df_students)
    
    if total_registered == 0:
        print("No registered students found in database. Cannot generate report.")
        return False
        
    present_rolls = set(df_attendance['roll_number'].tolist())
    total_present = len(present_rolls)
    total_absent = total_registered - total_present
    attendance_rate = (total_present / total_registered) * 100

    # Emotion statistics
    emotion_counts = df_emotions['emotion'].value_counts().to_dict()
    total_emotion_logs = sum(emotion_counts.values())
    
    # Pre-fill standard keys
    all_emotions = ['happy', 'neutral', 'sad', 'surprise', 'angry', 'fear', 'disgust']
    for em in all_emotions:
        if em not in emotion_counts:
            emotion_counts[em] = 0

    # Calculate Engagement Score
    positive_emotions = emotion_counts.get('happy', 0) + emotion_counts.get('neutral', 0) + emotion_counts.get('surprise', 0)
    engagement_score = (positive_emotions / total_emotion_logs * 100) if total_emotion_logs > 0 else 0.0

    # Build student tabular details
    student_rows = []
    
    for _, student in df_students.iterrows():
        roll = student['roll_number']
        name = student['name']
        
        # Check-in time
        att_match = df_attendance[df_attendance['roll_number'] == roll]
        check_in = att_match.iloc[0]['time'] if not att_match.empty else "Absent"
        
        # Emotion logs for student
        stud_emotions = df_emotions[df_emotions['roll_number'] == roll]['emotion'].tolist()
        
        if len(stud_emotions) > 0:
            # Most frequent emotion
            dom_emotion = max(set(stud_emotions), key=stud_emotions.count)
            dom_emotion = dom_emotion.capitalize()
            
            # Disengaged flags (sad, angry, fear)
            disengaged_count = sum(1 for em in stud_emotions if em.lower() in ['sad', 'angry', 'fear'])
            status = "Needs Attention" if disengaged_count >= 2 else "Engaged"
        else:
            dom_emotion = "N/A"
            status = "Absent" if check_in == "Absent" else "Neutral"
            
        student_rows.append([roll, name, check_in, dom_emotion, status])

    # --- Start Matplotlib PDF Generation ---
    with PdfPages(pdf_path) as pdf:
        
        # PAGE 1: Dashboard Summary
        fig1, ax1 = plt.subplots(figsize=(8.5, 11))
        fig1.patch.set_facecolor('#ffffff')
        ax1.axis('off')

        # Header Title
        plt.text(0.5, 0.94, "CLASSROOM SENTIMENT & ATTENDANCE REPORT", 
                 fontsize=18, fontweight='bold', ha='center', color='#1e1b4b')
        plt.text(0.5, 0.90, f"Date: {date_str}  |  Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}", 
                 fontsize=10, ha='center', color='#475569')
        
        # Divider Line
        plt.plot([0.05, 0.95], [0.87, 0.87], color='#cbd5e1', lw=1.5, transform=ax1.transAxes)

        # KPI Summary Cards (drawn with rectangles)
        kpis = [
            {"title": "Total Registered", "val": f"{total_registered}", "color": "#1e293b", "x": 0.05, "w": 0.26},
            {"title": "Present / Absent", "val": f"{total_present} / {total_absent}", "color": "#0284c7", "x": 0.35, "w": 0.30},
            {"title": "Engagement Score", "val": f"{engagement_score:.1f}%" if total_emotion_logs > 0 else "N/A", "color": "#16a34a", "x": 0.69, "w": 0.26}
        ]

        for kpi in kpis:
            # Draw bounding box
            rect = plt.Rectangle((kpi["x"], 0.72), kpi["w"], 0.12, fill=True, 
                                 facecolor='#f8fafc', edgecolor='#e2e8f0', lw=1.5, transform=ax1.transAxes)
            ax1.add_patch(rect)
            
            # Print card text
            plt.text(kpi["x"] + kpi["w"]/2, 0.80, kpi["title"].upper(), 
                     fontsize=8, fontweight='bold', ha='center', color='#64748b', transform=ax1.transAxes)
            plt.text(kpi["x"] + kpi["w"]/2, 0.74, kpi["val"], 
                     fontsize=18, fontweight='bold', ha='center', color=kpi["color"], transform=ax1.transAxes)

        # Draw Chart Title
        plt.text(0.5, 0.65, "Classroom Mood Distribution Today", 
                 fontsize=13, fontweight='bold', ha='center', color='#0f172a')

        # Draw Pie Chart
        ax_pie = fig1.add_axes([0.15, 0.20, 0.7, 0.40])
        
        active_emotions = {k: v for k, v in emotion_counts.items() if v > 0}
        
        if len(active_emotions) > 0:
            labels = [k.capitalize() for k in active_emotions.keys()]
            sizes = list(active_emotions.values())
            
            # Colors corresponding to emotions
            color_map = {
                'Happy': '#22c55e',     # Emerald Green
                'Neutral': '#0ea5e9',   # Sky Blue
                'Surprise': '#a855f7',  # Purple
                'Sad': '#ef4444',       # Red
                'Angry': '#f97316',     # Orange
                'Fear': '#eab308',      # Yellow
                'Disgust': '#84cc16'    # Lime Green
            }
            colors = [color_map.get(label, '#94a3b8') for label in labels]
            
            wedges, texts, autotexts = ax_pie.pie(
                sizes, 
                labels=labels, 
                autopct='%1.1f%%', 
                colors=colors,
                startangle=140,
                textprops=dict(color="#1e293b", weight="semibold", size=10)
            )
            # Make percentages lighter color for readability
            for autotext in autotexts:
                autotext.set_color('white')
        else:
            ax_pie.axis('off')
            ax_pie.text(0.5, 0.5, "No facial emotion samples logged on this date.\nEnsure students are registered and the tracking camera is running.", 
                        fontsize=11, ha='center', va='center', style='italic', color='#64748b')

        # Footer Notice
        plt.text(0.5, 0.05, "Smart Attendance System • Classroom Analytics Report", 
                 fontsize=8, ha='center', color='#94a3b8', transform=ax1.transAxes)
        
        pdf.savefig(fig1)
        plt.close(fig1)

        # PAGE 2: Student Breakdown Table
        fig2, ax2 = plt.subplots(figsize=(8.5, 11))
        fig2.patch.set_facecolor('#ffffff')
        ax2.axis('off')

        # Header Title
        plt.text(0.5, 0.94, "STUDENT ATTENDANCE & SENTIMENT METRICS", 
                 fontsize=15, fontweight='bold', ha='center', color='#1e1b4b')
        plt.text(0.5, 0.91, f"Detailed Student Activity Log  |  Date: {date_str}", 
                 fontsize=10, ha='center', color='#64748b')
        
        # Divider Line
        plt.plot([0.05, 0.95], [0.88, 0.88], color='#cbd5e1', lw=1.5, transform=ax2.transAxes)

        # Create Table Structure
        headers = ['Roll Number', 'Student Name', 'Check-in Time', 'Dominant Mood', 'Status Alert']
        
        # Render table object
        ax_table = fig2.add_axes([0.05, 0.08, 0.9, 0.76])
        ax_table.axis('off')
        
        table = ax_table.table(
            cellText=student_rows, 
            colLabels=headers, 
            loc='upper center', 
            cellLoc='center'
        )
        
        # Table Styling
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.0, 1.8)
        
        # Format Headers
        for col_idx in range(len(headers)):
            cell = table[(0, col_idx)]
            cell.set_facecolor('#1e1b4b')
            cell.get_text().set_color('#ffffff')
            cell.get_text().set_weight('bold')
            cell.set_edgecolor('#cbd5e1')
            
        # Format rows and add color highlighting
        for row_idx, row_data in enumerate(student_rows):
            # Table is 1-indexed for content rows (row 0 is header)
            tbl_row = row_idx + 1
            status_val = row_data[4]
            check_in_val = row_data[2]
            
            # Alternating background color
            bg_color = '#f8fafc' if row_idx % 2 == 0 else '#ffffff'
            
            for col_idx in range(len(headers)):
                cell = table[(tbl_row, col_idx)]
                cell.set_facecolor(bg_color)
                cell.set_edgecolor('#e2e8f0')
                
                # Check alert highlights
                if status_val == "Needs Attention" and col_idx == 4:
                    cell.get_text().set_color('#ef4444') # Red warning text
                    cell.get_text().set_weight('bold')
                elif status_val == "Absent" and col_idx == 4:
                    cell.get_text().set_color('#94a3b8') # Slate gray
                elif status_val == "Engaged" and col_idx == 4:
                    cell.get_text().set_color('#22c55e') # Green ok text
                    cell.get_text().set_weight('bold')
                    
                # Highlight check-in time if absent
                if check_in_val == "Absent" and col_idx == 2:
                    cell.get_text().set_color('#dc2626')
                    cell.get_text().set_weight('semibold')

        # Footer Notice
        plt.text(0.5, 0.03, "Smart Attendance System • Classroom Analytics Report", 
                 fontsize=8, ha='center', color='#94a3b8', transform=ax2.transAxes)
        
        pdf.savefig(fig2)
        plt.close(fig2)

    print(f"Report successfully compiled and saved to: {pdf_path}")
    return True

if __name__ == '__main__':
    # Initialize the database if absent
    initialize_db()
    
    # Process dates passed in CLI arguments
    import argparse
    parser = argparse.ArgumentParser(description="Export classroom analytics as a PDF report.")
    parser.add_argument("date", nargs="?", default=None, help="Target date in YYYY-MM-DD format (default: current date)")
    args = parser.parse_args()
    
    target_date = args.date
    if not target_date:
        target_date = datetime.now().strftime("%Y-%m-%d")
        
    generate_pdf_report(target_date)
