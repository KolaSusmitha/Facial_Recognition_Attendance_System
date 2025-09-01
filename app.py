import os
import sqlite3
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.utils import secure_filename
import cv2
import face_recognition

# ---------------- CONFIG ----------------
APP_SECRET = os.environ.get("APP_SECRET", "change-me")
ADMIN_USER = os.environ.get("ADMIN_USER", "admin")
ADMIN_PASS = os.environ.get("ADMIN_PASS", "admin123")

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "database.db")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "images")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = APP_SECRET

# ---------------- DATABASE ----------------
def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_conn()
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS students (
            sno INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_no TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            image TEXT NOT NULL
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS attendance_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            roll_no TEXT NOT NULL,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# ---------------- FACE UTILITIES ----------------
def load_encoding_from_image(path: str):
    img = face_recognition.load_image_file(path)
    encs = face_recognition.face_encodings(img)
    if len(encs) == 0:
        return None
    return encs[0]

# ---------------- LOGIN ----------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if username == ADMIN_USER and password == ADMIN_PASS:
            session["logged_in"] = True
            return redirect(url_for("dashboard"))
        flash("Invalid credentials", "danger")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("logged_in", None)
    return redirect(url_for("login"))

def login_required(func):
    from functools import wraps
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not session.get("logged_in"):
            return redirect(url_for("login"))
        return func(*args, **kwargs)
    return wrapper

# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html")

# ---------------- REGISTER STUDENT ----------------
@app.route("/register", methods=["GET", "POST"])
@login_required
def register():
    if request.method == "POST":
        roll_no = request.form.get("roll_no", "").strip()
        name = request.form.get("name", "").strip()
        image_file = request.files.get("image")

        if not roll_no or not name or not image_file:
            flash("All fields are required.", "warning")
            return redirect(url_for("register"))

        filename = secure_filename(image_file.filename)
        save_path = os.path.join(UPLOAD_DIR, filename)
        image_file.save(save_path)

        try:
            encoding = load_encoding_from_image(save_path)
            if encoding is None:
                os.remove(save_path)
                flash("No face detected in uploaded image.", "warning")
                return redirect(url_for("register"))
        except Exception as e:
            if os.path.exists(save_path):
                os.remove(save_path)
            flash(f"Failed to process image: {e}", "danger")
            return redirect(url_for("register"))

        try:
            conn = get_conn()
            c = conn.cursor()
            c.execute("INSERT INTO students (roll_no, name, image) VALUES (?, ?, ?)",
                      (roll_no, name, f"static/images/{filename}"))
            conn.commit()
            flash("Student registered successfully!", "success")
        except sqlite3.IntegrityError:
            flash("Roll number already exists!", "danger")
        finally:
            conn.close()
        return redirect(url_for("dashboard"))

    return render_template("register.html")

# ---------------- VERIFY & MARK ATTENDANCE ----------------

def verify_and_mark_attendance(roll_no: str, tolerance=0.5):
    conn = get_conn()
    student = conn.execute("SELECT * FROM students WHERE roll_no=?", (roll_no,)).fetchone()
    conn.close()

    if not student:
        flash("Student not found.", "danger")
        return False

    registered_encoding = load_encoding_from_image(os.path.join(BASE_DIR, student["image"]))
    if registered_encoding is None:
        flash("Registered image has no detectable face.", "danger")
        return False

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        flash("Cannot access webcam.", "danger")
        return False

    recognized = False
    unknown_detected = False

    # Capture only **one frame**
    ret, frame = cap.read()
    cap.release()
    cv2.destroyAllWindows()

    if not ret:
        flash("Failed to capture image from webcam.", "danger")
        return False

    # Resize for speed
    small_frame = cv2.resize(frame, (0, 0), fx=0.15, fy=0.15)
    rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    if len(face_encodings) == 0:
        recognized = False
    elif len(face_encodings) > 1:
        recognized = False
        unknown_detected = True
    else:
        distance = face_recognition.face_distance([registered_encoding], face_encodings[0])[0]
        recognized = distance <= tolerance

    # Mark attendance in DB
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")
    status = "present" if recognized else "absent"

    conn = get_conn()
    conn.execute(
        "INSERT INTO attendance_records (roll_no, name, date, time, status) VALUES (?, ?, ?, ?, ?)",
        (roll_no, student["name"], date, time, status)
    )
    conn.commit()
    conn.close()

    # Flash messages
    if recognized:
        flash(f"Attendance marked PRESENT for {student['name']}", "success")
    elif unknown_detected:
        flash(f"Multiple faces detected! Attendance NOT marked for {student['name']}", "danger")
    else:
        flash(f"Face not recognized. Attendance marked ABSENT for {student['name']}", "danger")

    return recognized


# ---------------- TAKE ATTENDANCE ----------------
@app.route("/attendance", methods=["GET", "POST"])
@login_required
def attendance():
    conn = get_conn()
    students = conn.execute("SELECT * FROM students ORDER BY sno DESC").fetchall()
    conn.close()

    if request.method == "POST":
        roll_no = request.form.get("roll_no", "").strip()
        if not roll_no:
            flash("Please enter Roll Number", "warning")
            return redirect(url_for("attendance"))
        verify_and_mark_attendance(roll_no)
        return redirect(url_for("attendance"))

    return render_template("attendance.html", students=students)

@app.route("/mark/<roll_no>")
@login_required
def mark_for_student(roll_no):
    verify_and_mark_attendance(roll_no)
    return redirect(url_for("attendance"))

# ---------------- ATTENDANCE RECORDS ----------------
from collections import defaultdict

@app.route("/records")
@login_required
def records():
    conn = get_conn()
    records = conn.execute("SELECT * FROM attendance_records ORDER BY date DESC, time DESC").fetchall()
    conn.close()

    grouped_records = defaultdict(list)
    for r in records:
        grouped_records[r["date"]].append(r)
    sorted_dates = sorted(grouped_records.keys(), reverse=True)

    return render_template("records.html", grouped_records=grouped_records, sorted_dates=sorted_dates)

# ---------------- MAIN ----------------
if __name__ == "__main__":
    app.run(debug=True)
