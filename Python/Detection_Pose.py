
import cv2
import mediapipe as mp
import math
import threading
import time
import csv
import os
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import pygame

# -----------------------------
# Config
# -----------------------------
EYE_CLOSURE_THRESHOLD = 0.23
EYE_CLOSURE_SECONDS = 2.0
MISSING_SECONDS = 3.0
LOOK_AWAY_SECONDS = 3.0
FOCUS_RECORD_INTERVAL = 5.0  # seconds to periodically write focus status
ALERT_AUDIO_FILE = "warning-alarm-loop-1-279206.mp3"  # replace with available file
SNAPSHOT_DIR = "snapshots"
LOG_FILE = "logs.csv"

os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# -----------------------------
# Mediapipe init
# -----------------------------
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh

# Eye landmark indices (Mediapipe Face Mesh)
LEFT_EYE_IDX = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]

# -----------------------------
# Audio alert (pygame)
# -----------------------------
pygame.mixer.init()
alert_channel = None

def start_alert_sound():
    try:
        if os.path.exists(ALERT_AUDIO_FILE):
            pygame.mixer.music.load(ALERT_AUDIO_FILE)
            pygame.mixer.music.play(-1)
        else:
            # fallback: simple beep
            pygame.mixer.music.stop()
    except Exception as e:
        print("Alert sound error:", e)

def stop_alert_sound():
    try:
        pygame.mixer.music.stop()
    except Exception:
        pass

# -----------------------------
# Utilities
# -----------------------------

def euclidean(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def eye_aspect_ratio(landmarks, eye_idx):
    try:
        p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_idx]
        ear = (euclidean(p2, p6) + euclidean(p3, p5)) / (2.0 * euclidean(p1, p4))
        return ear
    except Exception:
        return 1.0

# simple head turn heuristic using nose and face side points
def head_turn(face_landmarks, image_width):
    try:
        nose = face_landmarks[1]
        left_face = face_landmarks[234]
        right_face = face_landmarks[454]

        nose_x = nose.x * image_width
        left_x = left_face.x * image_width
        right_x = right_face.x * image_width

        span = right_x - left_x
        if span <= 0:
            return "UNKNOWN"

        relative = (nose_x - left_x) / span

        if relative < 0.35:
            return "NHIN PHAI"
        elif relative > 0.65:
            return "NHIN TRAI"
        else:
            return "NHIN THANG"
    except Exception:
        return "KHONG ROST"

# Logging
log_lock = threading.Lock()

def log_event(event_type, details=""):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with log_lock:
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([ts, event_type, details])

# Snapshot
snap_count = 0

def save_snapshot(frame, prefix="violation"):
    global snap_count
    snap_count += 1
    filename = os.path.join(SNAPSHOT_DIR, f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{snap_count}.jpg")
    cv2.imwrite(filename, frame)
    return filename

# -----------------------------
# Video capture thread with detection
# -----------------------------
class CaptureThread(threading.Thread):
    def __init__(self, app, cam_index=0):
        super().__init__()
        self.app = app
        self.cam_index = cam_index
        self.running = False
        self.cap = None

    def run(self):
        self.cap = cv2.VideoCapture(self.cam_index)
        if not self.cap.isOpened():
            messagebox.showerror("Camera error", "Không mở được camera")
            return

        # mediapipe contexts
        with mp_pose.Pose(static_image_mode=False, model_complexity=1,
                          min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose, \
             mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                   min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh:

            self.running = True

            # state variables
            eye_closed_start = None
            missing_start = None
            lookaway_start = None
            alert_active = False
            last_focus_record = time.time()

            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False

                pose_res = pose.process(rgb)
                face_res = face_mesh.process(rgb)
                rgb.flags.writeable = True

                # default labels
                pose_label = "KHONG PHAT HIEN"
                eye_label = "KHONG PHAT HIEN"
                gaze_label = "KHONG PHAT HIEN"
                focus = False

                # draw pose
                if pose_res.pose_landmarks:
                    mp_drawing.draw_landmarks(frame, pose_res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                    pose_label = self.classify_pose(pose_res.pose_landmarks.landmark, h, w)

                has_face = False
                eye_closed_now = False

                if face_res.multi_face_landmarks:
                    try:
                        face_land = face_res.multi_face_landmarks[0].landmark
                        has_face = True
                        left_ear = eye_aspect_ratio(face_land, LEFT_EYE_IDX)
                        right_ear = eye_aspect_ratio(face_land, RIGHT_EYE_IDX)
                        ear = (left_ear + right_ear) / 2.0

                        eye_label = f"EAR:{ear:.2f}"
                        if ear < EYE_CLOSURE_THRESHOLD:
                            eye_closed_now = True

                        gaze_label = head_turn(face_land, w)

                        # draw face landmarks small
                        mp_drawing.draw_landmarks(frame, face_res.multi_face_landmarks[0], mp_face_mesh.FACEMESH_TESSELATION,
                                                  mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1),
                                                  mp_drawing.DrawingSpec(color=(0,128,255), thickness=1))
                    except Exception as e:
                        # ignore face failures
                        pass

                t = time.time()

                # missing-face detection
                if not has_face:
                    if missing_start is None:
                        missing_start = t
                    elif t - missing_start >= MISSING_SECONDS:
                        # violation
                        cv2.putText(frame, "CANH BAO: ROI KHOI MAN HINH", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                        if not alert_active:
                            start_alert_sound()
                            alert_active = True
                            save_snapshot(frame, prefix="missing")
                            log_event("MISSING", f"No face for {MISSING_SECONDS}s")
                else:
                    missing_start = None

                # look-away detection
                if has_face and gaze_label in ("NHIN TRAI", "NHIN PHAI"):
                    if lookaway_start is None:
                        lookaway_start = t
                    elif t - lookaway_start >= LOOK_AWAY_SECONDS:
                        cv2.putText(frame, "CANH BAO: KHONG TAP TRUNG", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                        if not alert_active:
                            start_alert_sound()
                            alert_active = True
                            save_snapshot(frame, prefix="lookaway")
                            log_event("LOOKAWAY", f"Gaze {gaze_label} for {LOOK_AWAY_SECONDS}s")
                else:
                    lookaway_start = None

                # eye-closure / drowsiness detection
                if eye_closed_now:
                    if eye_closed_start is None:
                        eye_closed_start = t
                    elif t - eye_closed_start >= EYE_CLOSURE_SECONDS:
                        cv2.putText(frame, "CANH BAO: NGU", (20, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
                        if not alert_active:
                            start_alert_sound()
                            alert_active = True
                            save_snapshot(frame, prefix="drowsy")
                            log_event("DROWSY", f"EAR low for {EYE_CLOSURE_SECONDS}s")
                else:
                    eye_closed_start = None

                # stop alert if no violation active
                if not (eye_closed_now or (missing_start is not None and time.time()-missing_start>=MISSING_SECONDS) or (lookaway_start is not None and time.time()-lookaway_start>=LOOK_AWAY_SECONDS)):
                    if alert_active:
                        stop_alert_sound()
                        alert_active = False

                # determine focus: must have face, not looking away, eyes open, and pose not 'ROI'/'NGOI' maybe
                focus = has_face and not eye_closed_now and gaze_label == "NHIN THANG"

                # periodic focus logging
                if time.time() - last_focus_record >= FOCUS_RECORD_INTERVAL:
                    log_event("FOCUS_STATUS", f"focus={focus}, pose={pose_label}, gaze={gaze_label}, ear={eye_label}")
                    last_focus_record = time.time()

                # overlay info
                cv2.rectangle(frame, (0,0), (420, 120), (0,0,0), -1)
                cv2.putText(frame, f"POSE: {pose_label}", (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                cv2.putText(frame, f"EYE: {eye_label}", (10,55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                cv2.putText(frame, f"GAZE: {gaze_label}", (10,85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                cv2.putText(frame, f"FOCUS: {'YES' if focus else 'NO'}", (10,110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

                # send frame to app
                self.app.update_frame(frame)

            # cleanup
            self.cap.release()
            stop_alert_sound()
            self.running = False

    def stop(self):
        self.running = False

    # reuse classify_pose from original but slightly adapted
    def classify_pose(self, landmarks, image_height, image_width):
        def to_px(pt):
            return int(pt.x * image_width), int(pt.y * image_height)

        try:
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]
            left_hip = landmarks[23]
            right_hip = landmarks[24]
            left_knee = landmarks[25]
            right_knee = landmarks[26]
            left_wrist = landmarks[15]
            right_wrist = landmarks[16]

            knee_visible = left_knee.visibility > 0.5 or right_knee.visibility > 0.5

            l_sh_y = to_px(left_shoulder)[1]
            r_sh_y = to_px(right_shoulder)[1]
            l_hip_y = to_px(left_hip)[1]
            r_hip_y = to_px(right_hip)[1]
            l_knee_y = to_px(left_knee)[1]
            r_knee_y = to_px(right_knee)[1]
            l_wrist_y = to_px(left_wrist)[1]
            r_wrist_y = to_px(right_wrist)[1]

            shoulder_y = (l_sh_y + r_sh_y) / 2
            hip_y = (l_hip_y + r_hip_y) / 2
            knee_y = (l_knee_y + r_knee_y) / 2 if knee_visible else hip_y
            wrist_y = min(l_wrist_y, r_wrist_y)

            hip_knee_diff = knee_y - hip_y

            label = "KHONG RO"

            if wrist_y < shoulder_y - 20:
                label = "GIO TAY"
            else:
                if not knee_visible:
                    label = "NGOI"
                else:
                    if hip_knee_diff > 120:
                        label = "DUNG"
                    elif hip_knee_diff > 40:
                        label = "NGOI"
                    else:
                        label = "KHONG RO"

            return label
        except Exception:
            return "KHONG RO"

# -----------------------------
# Tkinter GUI
# -----------------------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("AI Monitoring - Giám sát học sinh học online")

        self.video_panel = tk.Label(root)
        self.video_panel.grid(row=0, column=0, columnspan=3, padx=8, pady=8)

        self.status_frame = ttk.Frame(root)
        self.status_frame.grid(row=1, column=0, sticky="nsew", padx=8)

        ttk.Label(self.status_frame, text="Trạng thái:").grid(row=0, column=0, sticky="w")
        self.pose_var = tk.StringVar(value="-")
        self.eye_var = tk.StringVar(value="-")
        self.gaze_var = tk.StringVar(value="-")
        self.focus_var = tk.StringVar(value="-")

        ttk.Label(self.status_frame, textvariable=self.pose_var).grid(row=1, column=0, sticky="w")
        ttk.Label(self.status_frame, textvariable=self.eye_var).grid(row=2, column=0, sticky="w")
        ttk.Label(self.status_frame, textvariable=self.gaze_var).grid(row=3, column=0, sticky="w")
        ttk.Label(self.status_frame, textvariable=self.focus_var).grid(row=4, column=0, sticky="w")

        # controls
        ctrl_frame = ttk.Frame(root)
        ctrl_frame.grid(row=1, column=1, sticky="nsew", padx=8)

        self.start_btn = ttk.Button(ctrl_frame, text="Start", command=self.start)
        self.start_btn.grid(row=0, column=0, pady=4)
        self.stop_btn = ttk.Button(ctrl_frame, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.grid(row=1, column=0, pady=4)

        ttk.Label(ctrl_frame, text="Camera index:").grid(row=2, column=0)
        self.cam_index_var = tk.IntVar(value=0)
        ttk.Entry(ctrl_frame, textvariable=self.cam_index_var, width=5).grid(row=3, column=0)

        ttk.Button(ctrl_frame, text="Open Logs", command=self.open_logs).grid(row=4, column=0, pady=6)

        # snapshot button
        snap_frame = ttk.Frame(root)
        snap_frame.grid(row=1, column=2, sticky="nsew", padx=8)
        ttk.Button(snap_frame, text="Snapshot Now", command=self.snapshot_now).grid(row=0, column=0, pady=4)

        self.capture_thread = None
        self.current_frame = None
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def start(self):
        if self.capture_thread and self.capture_thread.running:
            return
        idx = self.cam_index_var.get()
        self.capture_thread = CaptureThread(self, cam_index=idx)
        self.capture_thread.daemon = True
        self.capture_thread.start()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        log_event("START", f"camera={idx}")

    def stop(self):
        if self.capture_thread:
            self.capture_thread.stop()
            self.capture_thread = None
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        log_event("STOP", "")

    def update_frame(self, frame):
        # called from capture thread
        self.current_frame = frame.copy()
        # convert color to ImageTk
        b,g,r = cv2.split(frame)
        img = cv2.merge((r,g,b))
        img = Image.fromarray(img)
        img = img.resize((800, 450))
        imgtk = ImageTk.PhotoImage(image=img)
        # update UI on main thread
        self.video_panel.imgtk = imgtk
        self.video_panel.config(image=imgtk)



    def snapshot_now(self):
        if self.current_frame is not None:
            fn = save_snapshot(self.current_frame, prefix="manual")
            messagebox.showinfo("Snapshot", f"Saved {fn}")
            log_event("SNAPSHOT", fn)
        else:
            messagebox.showwarning("Snapshot", "No frame available")

    def open_logs(self):
        try:
            os.startfile(LOG_FILE)
        except Exception:
            messagebox.showinfo("Logs", f"Log file: {os.path.abspath(LOG_FILE)}")

    def _on_close(self):
        if self.capture_thread:
            self.capture_thread.stop()
        stop_alert_sound()
        self.root.destroy()

# -----------------------------
# Entry
# -----------------------------
if __name__ == "__main__":
    # ensure log header
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "event", "details"])

    root = tk.Tk()
    app = App(root)
    root.mainloop()
