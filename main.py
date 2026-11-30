
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import json
import csv
import shutil
import time
from datetime import datetime, date

# ==========================================================
# CONFIGURATION
# ==========================================================

DATASET = "dataset"
TRAINER = "trainer"

STUDENT_FILE = "students.json"
ATTENDANCE_FILE = "attendance.csv"
MODEL_FILE = os.path.join(TRAINER, "face_model.yml")

SAMPLES = 30
CONFIDENCE_LIMIT = 55
CAPTURE_INTERVAL = 0.7
RECOGNITION_COOLDOWN = 15

ATTENDANCE_FIELDS = [
    "Student ID",
    "Name",
    "Date",
    "Entry Time",
    "Exit Time",
    "Status"
]

os.makedirs(DATASET, exist_ok=True)
os.makedirs(TRAINER, exist_ok=True)

# ==========================================================
# STUDENT DATA
# ==========================================================

def load_students():
    if not os.path.exists(STUDENT_FILE):
        return {}

    try:
        with open(STUDENT_FILE, "r") as file:
            data = json.load(file)

        for student_id, value in list(data.items()):
            if isinstance(value, str):
                data[student_id] = {"name": value}

        return data

    except (json.JSONDecodeError, OSError):
        return {}


students = load_students()


def save_students():
    with open(STUDENT_FILE, "w") as file:
        json.dump(students, file, indent=4)


# ==========================================================
# ATTENDANCE STORAGE
# ==========================================================

def create_attendance_file():
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=ATTENDANCE_FIELDS
            )
            writer.writeheader()


def load_attendance():
    create_attendance_file()
    rows = []

    with open(ATTENDANCE_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            for field in ATTENDANCE_FIELDS:
                row.setdefault(field, "")
            rows.append(row)

    return rows


def save_attendance(rows):
    with open(ATTENDANCE_FILE, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=ATTENDANCE_FIELDS
        )
        writer.writeheader()
        writer.writerows(rows)


create_attendance_file()

# ==========================================================
# FACE RECOGNITION
# ==========================================================

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

recognizer = cv2.face.LBPHFaceRecognizer_create()

# ==========================================================
# APPLICATION
# ==========================================================

class FaceAttendanceApp:

    def __init__(self, root):

        self.root = root
        self.root.title("Face Recognition Attendance System")
        self.root.geometry("1150x760")
        self.root.minsize(1000, 680)
        self.root.configure(bg="#eaf0f6")

        self.camera = None
        self.camera_running = False

        self.capture_mode = False
        self.capture_id = None
        self.sample_count = 0
        self.last_capture_time = 0

        self.last_marked = {}
        self.mode = tk.StringVar(value="Entry")

        self.build_gui()

    # ======================================================
    # GUI
    # ======================================================

    def build_gui(self):

        title = tk.Label(
            self.root,
            text="FACE RECOGNITION ATTENDANCE SYSTEM",
            font=("Arial", 22, "bold"),
            bg="#243b55",
            fg="white",
            pady=18
        )
        title.pack(fill="x")

        main_frame = tk.Frame(
            self.root,
            bg="#eaf0f6"
        )
        main_frame.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=15
        )

        # LEFT PANEL
        left_frame = tk.Frame(
            main_frame,
            bg="white",
            width=330,
            padx=15,
            pady=15
        )
        left_frame.pack(
            side="left",
            fill="y",
            padx=(0, 15)
        )
        left_frame.pack_propagate(False)

        tk.Label(
            left_frame,
            text="Student Registration",
            font=("Arial", 16, "bold"),
            bg="white",
            fg="#243b55"
        ).pack(pady=12)

        tk.Label(
            left_frame,
            text="Student ID",
            font=("Arial", 11, "bold"),
            bg="white",
            fg="#243b55"
        ).pack(anchor="w", pady=(10, 4))

        self.id_entry = tk.Entry(
            left_frame,
            font=("Arial", 12),
            bg="white",
            fg="#222222",
            insertbackground="#222222",
            relief="solid",
            bd=2,
            highlightthickness=1,
            highlightbackground="#aab7c4",
            highlightcolor="#2874a6"
        )
        self.id_entry.pack(fill="x", ipady=7)

        tk.Label(
            left_frame,
            text="Student Name",
            font=("Arial", 11, "bold"),
            bg="white",
            fg="#243b55"
        ).pack(anchor="w", pady=(12, 4))

        self.name_entry = tk.Entry(
            left_frame,
            font=("Arial", 12),
            bg="white",
            fg="#222222",
            insertbackground="#222222",
            relief="solid",
            bd=2,
            highlightthickness=1,
            highlightbackground="#aab7c4",
            highlightcolor="#2874a6"
        )
        self.name_entry.pack(fill="x", ipady=7)

        self.create_button(
            left_frame,
            "Register Student & Capture Face",
            self.register_student
        )

        self.create_button(
            left_frame,
            "Delete Student",
            self.delete_student
        )

        self.create_button(
            left_frame,
            "Train Face Recognition Model",
            self.train_model
        )

        ttk.Separator(
            left_frame,
            orient="horizontal"
        ).pack(fill="x", pady=12)

        tk.Label(
            left_frame,
            text="Attendance Mode",
            font=("Arial", 14, "bold"),
            bg="white",
            fg="#243b55"
        ).pack(pady=8)

        tk.Radiobutton(
            left_frame,
            text="Entry",
            variable=self.mode,
            value="Entry",
            bg="white",
            fg="#243b55",
            activebackground="white",
            activeforeground="#243b55",
            selectcolor="white",
            font=("Arial", 11)
        ).pack(anchor="w")

        tk.Radiobutton(
            left_frame,
            text="Exit",
            variable=self.mode,
            value="Exit",
            bg="white",
            fg="#243b55",
            activebackground="white",
            activeforeground="#243b55",
            selectcolor="white",
            font=("Arial", 11)
        ).pack(anchor="w")

        self.create_button(
            left_frame,
            "Start Attendance Camera",
            self.start_attendance
        )

        self.create_button(
            left_frame,
            "Stop Camera",
            self.stop_camera
        )

        self.create_button(
            left_frame,
            "View Attendance Report",
            self.show_report
        )

        self.create_button(
            left_frame,
            "Exit Application",
            self.close_app
        )

        # CAPTURE PROGRESS
        tk.Label(
            left_frame,
            text="Face Capture Progress",
            font=("Arial", 10, "bold"),
            bg="white",
            fg="#243b55"
        ).pack(pady=(14, 5))

        self.progress = ttk.Progressbar(
            left_frame,
            orient="horizontal",
            length=260,
            mode="determinate",
            maximum=SAMPLES
        )
        self.progress.pack(fill="x")

        self.progress_label = tk.Label(
            left_frame,
            text="0 / 30 samples",
            font=("Arial", 10),
            bg="white",
            fg="#243b55"
        )
        self.progress_label.pack(pady=4)

        # CAMERA PANEL
        right_frame = tk.Frame(
            main_frame,
            bg="white",
            padx=15,
            pady=15
        )
        right_frame.pack(
            side="right",
            fill="both",
            expand=True
        )

        tk.Label(
            right_frame,
            text="Live Camera",
            font=("Arial", 16, "bold"),
            bg="white",
            fg="#243b55"
        ).pack(pady=10)

        self.camera_label = tk.Label(
            right_frame,
            text="Camera is currently stopped",
            bg="#dce6f1",
            fg="#243b55",
            font=("Arial", 14, "bold")
        )
        self.camera_label.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )

        self.status_label = tk.Label(
            right_frame,
            text="Status: Ready",
            font=("Arial", 12, "bold"),
            bg="white",
            fg="#243b55",
            wraplength=700
        )
        self.status_label.pack(pady=10)

    # ======================================================
    # BUTTON STYLE
    # ======================================================

    def create_button(self, parent, text, command):

        tk.Button(
            parent,
            text=text,
            command=command,
            font=("Arial", 10, "bold"),
            bg="#243b55",
            fg="white",
            activebackground="#3c6382",
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            pady=9,
            highlightthickness=0
        ).pack(fill="x", pady=5)

    # ======================================================
    # REGISTER
    # ======================================================

    def register_student(self):

        student_id = self.id_entry.get().strip()
        name = self.name_entry.get().strip()

        if not student_id or not name:
            messagebox.showwarning(
                "Missing Details",
                "Please enter Student ID and Student Name."
            )
            return

        if not student_id.isdigit():
            messagebox.showwarning(
                "Invalid ID",
                "Student ID must contain numbers only."
            )
            return

        if student_id in students:
            messagebox.showwarning(
                "Already Registered",
                "This Student ID is already registered."
            )
            return

        students[student_id] = {"name": name}
        save_students()

        self.id_entry.delete(0, tk.END)
        self.name_entry.delete(0, tk.END)

        self.capture_id = student_id
        self.sample_count = 0
        self.progress["value"] = 0
        self.progress_label.config(text="0 / 30 samples")
        self.capture_mode = True
        self.last_capture_time = 0

        if not self.start_camera():

            self.capture_mode = False
            students.pop(student_id, None)
            save_students()

            messagebox.showerror(
                "Camera Error",
                "Could not open the camera. Check camera permission."
            )
            return

        self.status_label.config(
            text="Look at the camera. Slowly change your head angle."
        )

    # ======================================================
    # DELETE STUDENT
    # ======================================================

    def delete_student(self):

        student_id = self.id_entry.get().strip()

        if not student_id:
            messagebox.showwarning(
                "Missing ID",
                "Enter the Student ID in the first box."
            )
            return

        if student_id not in students:
            messagebox.showerror(
                "Not Found",
                "Student ID does not exist."
            )
            return

        confirm = messagebox.askyesno(
            "Confirm Delete",
            f"Delete {students[student_id]['name']}?"
        )

        if not confirm:
            return

        students.pop(student_id)
        save_students()

        folder = os.path.join(DATASET, student_id)

        if os.path.exists(folder):
            shutil.rmtree(folder)

        if os.path.exists(MODEL_FILE):
            os.remove(MODEL_FILE)

        self.id_entry.delete(0, tk.END)

        messagebox.showinfo(
            "Deleted",
            "Student deleted successfully.\n"
            "Train the model again."
        )

    # ======================================================
    # CAMERA
    # ======================================================

    def start_camera(self):

        if self.camera_running:
            return True

        self.camera = cv2.VideoCapture(0)

        if not self.camera.isOpened():

            self.camera.release()
            self.camera = None
            return False

        self.camera_running = True
        self.update_camera()

        return True

    # ======================================================
    # UPDATE FRAME
    # ======================================================

    def update_camera(self):

        if not self.camera_running or self.camera is None:
            return

        success, frame = self.camera.read()

        if not success:
            self.stop_camera()
            return

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(100, 100)
        )

        # Capture mode
        if self.capture_mode:

            if len(faces) > 0:

                # Select the largest detected face
                x, y, w, h = max(
                    faces,
                    key=lambda f: f[2] * f[3]
                )

                face = gray[y:y+h, x:x+w]

                current_time = time.time()

                if (
                    current_time - self.last_capture_time
                    >= CAPTURE_INTERVAL
                ):

                    self.capture_face(face)
                    self.last_capture_time = current_time

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+w, y+h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Face detected",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            else:

                self.status_label.config(
                    text="No face detected. Move into the camera view."
                )

        # Recognition mode
        elif os.path.exists(MODEL_FILE):

            for (x, y, w, h) in faces:

                face = gray[y:y+h, x:x+w]

                try:

                    student_id, confidence = recognizer.predict(
                        cv2.resize(face, (200, 200))
                    )

                    if (
                        confidence < CONFIDENCE_LIMIT
                        and str(student_id) in students
                    ):

                        student_id = str(student_id)

                        name = students[student_id]["name"]

                        label = f"{name} ({student_id})"

                        self.mark_attendance(student_id)

                    else:
                        label = "Unknown Face"

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x+w, y+h),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                except cv2.error:
                    label = "Recognition Error"

        elif not self.capture_mode:

            for (x, y, w, h) in faces:

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+w, y+h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Train model first",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        # Display camera
        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(frame)
        image = image.resize((700, 500))

        photo = ImageTk.PhotoImage(image)

        self.camera_label.config(
            image=photo,
            text=""
        )

        self.camera_label.image = photo

        if self.camera_running:
            self.root.after(20, self.update_camera)

    # ======================================================
    # CAPTURE FACE
    # ======================================================

    def capture_face(self, face):

        folder = os.path.join(
            DATASET,
            self.capture_id
        )

        os.makedirs(folder, exist_ok=True)

        filename = os.path.join(
            folder,
            f"{self.sample_count}.jpg"
        )

        resized_face = cv2.resize(
            face,
            (200, 200)
        )

        cv2.imwrite(
            filename,
            resized_face
        )

        self.sample_count += 1

        self.progress["value"] = self.sample_count

        self.progress_label.config(
            text=f"{self.sample_count} / {SAMPLES} samples"
        )

        self.status_label.config(
            text=f"Capturing... {self.sample_count}/{SAMPLES}. "
                 "Change your head angle slightly."
        )

        if self.sample_count >= SAMPLES:

            self.capture_mode = False
            self.stop_camera()

            messagebox.showinfo(
                "Registration Complete",
                "30 face samples captured successfully!\n\n"
                "Now click Train Face Recognition Model."
            )

    # ======================================================
    # TRAIN MODEL
    # ======================================================

    def train_model(self):

        faces = []
        labels = []

        for student_id in os.listdir(DATASET):

            folder = os.path.join(
                DATASET,
                student_id
            )

            if not os.path.isdir(folder):
                continue

            if student_id not in students:
                continue

            for filename in os.listdir(folder):

                if not filename.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):
                    continue

                path = os.path.join(
                    folder,
                    filename
                )

                image = cv2.imread(
                    path,
                    cv2.IMREAD_GRAYSCALE
                )

                if image is None:
                    continue

                image = cv2.resize(
                    image,
                    (200, 200)
                )

                faces.append(image)
                labels.append(int(student_id))

        if not faces:

            messagebox.showerror(
                "No Data",
                "No face samples found. Register students first."
            )
            return

        try:

            recognizer.train(
                faces,
                np.array(labels)
            )

            recognizer.save(MODEL_FILE)

            messagebox.showinfo(
                "Training Complete",
                f"Model trained successfully!\n\n"
                f"Students: {len(set(labels))}\n"
                f"Samples: {len(faces)}"
            )

        except cv2.error as error:

            messagebox.showerror(
                "Training Error",
                str(error)
            )

    # ======================================================
    # LOAD MODEL
    # ======================================================

    def load_model(self):

        if not os.path.exists(MODEL_FILE):
            return False

        try:
            recognizer.read(MODEL_FILE)
            return True

        except cv2.error:
            return False

    # ======================================================
    # START ATTENDANCE
    # ======================================================

    def start_attendance(self):

        if not self.load_model():

            messagebox.showerror(
                "Model Not Found",
                "Register students and train the model first."
            )
            return

        self.last_marked = {}

        if not self.start_camera():

            messagebox.showerror(
                "Camera Error",
                "Could not open the camera."
            )
            return

        self.status_label.config(
            text=f"Attendance Mode: {self.mode.get()}"
        )

    # ======================================================
    # MARK ATTENDANCE
    # ======================================================

    def mark_attendance(self, student_id):

        current_time = datetime.now()

        last_time = self.last_marked.get(student_id)

        if last_time:

            elapsed = (
                current_time - last_time
            ).total_seconds()

            if elapsed < RECOGNITION_COOLDOWN:
                return

        rows = load_attendance()

        today = date.today().strftime("%Y-%m-%d")

        current_clock = current_time.strftime("%H:%M:%S")

        student_name = students[student_id]["name"]

        record = None

        for row in rows:

            if (
                row["Student ID"] == student_id
                and row["Date"] == today
            ):
                record = row
                break

        # ENTRY
        if self.mode.get() == "Entry":

            if record is not None and record["Entry Time"]:

                self.status_label.config(
                    text=f"{student_name}: Entry already marked"
                )

                self.last_marked[student_id] = current_time
                return

            if record is None:

                record = {
                    "Student ID": student_id,
                    "Name": student_name,
                    "Date": today,
                    "Entry Time": current_clock,
                    "Exit Time": "",
                    "Status": "Present"
                }

                rows.append(record)

            else:

                record["Name"] = student_name
                record["Entry Time"] = current_clock
                record["Status"] = "Present"

            message = (
                f"{student_name}: Entry recorded at {current_clock}"
            )

        # EXIT
        else:

            if record is None or not record["Entry Time"]:

                self.status_label.config(
                    text=f"{student_name}: Entry not recorded yet"
                )
                return

            if record["Exit Time"]:

                self.status_label.config(
                    text=f"{student_name}: Exit already marked"
                )

                self.last_marked[student_id] = current_time
                return

            record["Exit Time"] = current_clock

            message = (
                f"{student_name}: Exit recorded at {current_clock}"
            )

        save_attendance(rows)

        self.last_marked[student_id] = current_time

        self.status_label.config(
            text=message
        )

    # ======================================================
    # STOP CAMERA
    # ======================================================

    def stop_camera(self):

        self.camera_running = False
        self.capture_mode = False

        if self.camera is not None:

            self.camera.release()
            self.camera = None

        self.camera_label.config(
            image="",
            text="Camera is currently stopped",
            bg="#dce6f1",
            fg="#243b55"
        )

        self.camera_label.image = None

        self.status_label.config(
            text="Status: Camera stopped"
        )

    # ======================================================
    # REPORT
    # ======================================================

    def show_report(self):

        report_window = tk.Toplevel(self.root)

        report_window.title("Attendance Report")
        report_window.geometry("950x550")
        report_window.configure(bg="white")

        today = date.today().strftime("%Y-%m-%d")

        tk.Label(
            report_window,
            text=f"Attendance Report - {today}",
            font=("Arial", 18, "bold"),
            bg="white",
            fg="#243b55"
        ).pack(pady=15)

        columns = (
            "Student ID",
            "Name",
            "Date",
            "Entry Time",
            "Exit Time",
            "Status"
        )

        table_frame = tk.Frame(
            report_window,
            bg="white"
        )

        table_frame.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=10
        )

        tree = ttk.Treeview(
            table_frame,
            columns=columns,
            show="headings"
        )

        for column in columns:

            tree.heading(
                column,
                text=column
            )

            tree.column(
                column,
                width=130,
                anchor="center"
            )

        scrollbar = ttk.Scrollbar(
            table_frame,
            orient="vertical",
            command=tree.yview
        )

        tree.configure(
            yscrollcommand=scrollbar.set
        )

        tree.pack(
            side="left",
            fill="both",
            expand=True
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

        tree.tag_configure(
            "present",
            foreground="green"
        )

        tree.tag_configure(
            "absent",
            foreground="red"
        )

        summary_label = tk.Label(
            report_window,
            text="",
            font=("Arial", 12, "bold"),
            bg="white",
            fg="#243b55"
        )
        summary_label.pack(pady=8)

        def refresh_report():

            for item in tree.get_children():
                tree.delete(item)

            rows = load_attendance()

            today_records = {}

            for row in rows:

                if row["Date"] == today:
                    today_records[row["Student ID"]] = row

            present_count = 0
            absent_count = 0

            for student_id, details in sorted(
                students.items(),
                key=lambda item: item[0]
            ):

                name = details["name"]

                record = today_records.get(student_id)

                if record and record["Entry Time"]:

                    entry_time = record["Entry Time"]
                    exit_time = record["Exit Time"]
                    status = "Present"

                    tag = "present"
                    present_count += 1

                else:

                    entry_time = "-"
                    exit_time = "-"
                    status = "Absent"

                    tag = "absent"
                    absent_count += 1

                tree.insert(
                    "",
                    "end",
                    values=(
                        student_id,
                        name,
                        today,
                        entry_time,
                        exit_time or "-",
                        status
                    ),
                    tags=(tag,)
                )

            summary_label.config(
                text=(
                    f"Present: {present_count}   "
                    f"Absent: {absent_count}   "
                    f"Total: {len(students)}"
                )
            )

        tk.Button(
            report_window,
            text="Refresh Report",
            command=refresh_report,
            font=("Arial", 11, "bold"),
            bg="#243b55",
            fg="white",
            activebackground="#3c6382",
            activeforeground="white",
            relief="flat",
            padx=20,
            pady=8
        ).pack(pady=10)

        refresh_report()

    # ======================================================
    # EXIT
    # ======================================================

    def close_app(self):

        self.stop_camera()
        self.root.destroy()


# ==========================================================
# RUN
# ==========================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = FaceAttendanceApp(root)

    root.protocol(
        "WM_DELETE_WINDOW",
        app.close_app
    )

    root.mainloop()


