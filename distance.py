import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from ultralytics import YOLO
from collections import deque
import matplotlib.pyplot as plt
import time
import csv
from datetime import datetime
import geocoder
import urllib.request
import mediapipe as mp
import math
from scipy.signal import savgol_filter
# === Posture & Alert Tracking ===
collapse_timestamps = {}
waving_buffer = {}
posture_status = {}
panic_zones = []

def check_duration(key, buffer_dict, threshold=3):
    now = time.time()
    if key not in buffer_dict:
        buffer_dict[key] = now
        return False
    if now - buffer_dict[key] > threshold:
        return True
    return False


# === Night Vision Toggle ===
night_vision_enabled = False

# === BlazePose Setup ===
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, model_complexity=1)

# === MiDaS Depth Setup ===
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
midas.eval().to("cpu")
transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(256),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# === Custom Colormap for Depth ===
def create_custom_blue_yellow_colormap():
    colormap = np.zeros((256, 1, 3), dtype=np.uint8)
    for i in range(256):
        if i < 128:
            colormap[i, 0, 0] = 255 - 2 * i
            colormap[i, 0, 1] = 2 * i
            colormap[i, 0, 2] = 255
        else:
            colormap[i, 0, 0] = 255
            colormap[i, 0, 1] = 255
            colormap[i, 0, 2] = 510 - 2 * i
    return colormap
custom_colormap = create_custom_blue_yellow_colormap()

# === Green Night Vision Filter ===
def apply_green_night_vision(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    night = np.zeros_like(frame)
    night[:, :, 1] = gray  # Green
    night[:, :, 0] = gray // 4  # Blue tint
    night[:, :, 2] = gray // 8  # Red dimmed
    night = cv2.normalize(night, None, 0, 255, cv2.NORM_MINMAX)
    return night

# === Camera Setup with OBS Virtual Camera Support ===
def safe_open_camera(index=0):
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        return cap
    print(f"⚠️ Camera index {index} not found.")
    return None

# 🟢 Set these indexes based on what your system detects:
cap_yolo = safe_open_camera(1)     # OBS Virtual Camera (check 1 or 2)
cap_thermal = safe_open_camera(1)  # MacBook webcam (or fallback)
cap_depth = safe_open_camera(1)    # Leave as is; fallback added later

# 🛡️ Add fallback checks
if not cap_yolo:
    raise RuntimeError("❌ OBS Virtual Camera not found. Start OBS VirtualCam or check index.")


# === Load YOLOv8 Models ===
human_model = YOLO("yolov8n.pt")
fire_model = YOLO("/Users/souryodiptodebnath/Desktop/drafs/crowd computing/yolov8n.pt")

# === Mapbox Setup ===
heading = 90
def get_live_heading(): return heading
def generate_map_image():
    lat, lon = 22.5726, 88.3639
    g = geocoder.ip('me')
    if g.latlng: lat, lon = g.latlng
    width, height = 640, 480
    zoom = 17
    access_token = "pk.eyJ1Ijoic291cnlvZGlwdG9kZWJuYXRoIiwiYSI6ImNtOWVscnl5MTBuZGYya3I3enQyN2RlbjEifQ.OFaqpWpx56ZzqY6iMZ_xCw"
    style = "satellite-v9"
    url = f"https://api.mapbox.com/styles/v1/mapbox/{style}/static/{lon},{lat},{zoom},0,0/{width}x{height}?access_token={access_token}"
    urllib.request.urlretrieve(url, "mapbox_map.png")
    img = cv2.imread("mapbox_map.png")
    head = get_live_heading()
    center = (width // 2, height // 2)
    length = 30
    rad = np.radians(head)
    pt1 = (int(center[0] + length * np.cos(rad)), int(center[1] - length * np.sin(rad)))
    pt2 = (int(center[0] + length * np.cos(rad + 2.5)), int(center[1] - length * np.sin(rad + 2.5)))
    pt3 = (int(center[0] + length * np.cos(rad - 2.5)), int(center[1] - length * np.sin(rad - 2.5)))
    cv2.drawContours(img, [np.array([pt1, pt2, pt3])], 0, (0, 255, 0), -1)
    cv2.putText(img, f'Lat: {lat:.4f}, Lon: {lon:.4f}', (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(img, f'Heading: {head}°', (10, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
    return img
# === BlazePose Injury Detection ===
def get_angle(y1, y2, x1, x2):
    return math.degrees(math.atan2(y2 - y1, x2 - x1))

def run_blazepose_on_yolo_detections(frame, boxes):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape
    for box in boxes:
        if int(box.cls[0]) != 0: continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        roi_rgb = frame_rgb[y1:y2, x1:x2]
        roi_bgr = frame[y1:y2, x1:x2]
        if roi_rgb.size == 0: continue

        results = pose.process(roi_rgb)
        if not results.pose_landmarks: continue

        mp.solutions.drawing_utils.draw_landmarks(
            roi_bgr, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp.solutions.drawing_styles.get_default_pose_landmarks_style()
        )
        landmarks = results.pose_landmarks.landmark
        key = f"{x1}_{y1}"

        # === Keypoints
        lh, rh = landmarks[mp_pose.PoseLandmark.LEFT_HIP], landmarks[mp_pose.PoseLandmark.RIGHT_HIP]
        ls, rs = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER], landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        le, re = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW], landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW]
        lw, rw = landmarks[mp_pose.PoseLandmark.LEFT_WRIST], landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]
        nose = landmarks[mp_pose.PoseLandmark.NOSE]

        # === Calculated Values
        torso_height = abs(((lh.y + rh.y)/2) - ((ls.y + rs.y)/2))
        shoulder_angle = get_angle(ls.y, rs.y, ls.x, rs.x)
        hip_angle = get_angle(lh.y, rh.y, lh.x, rh.x)
        body_tilt = get_angle(((ls.y + rs.y)/2), ((lh.y + rh.y)/2), ((ls.x + rs.x)/2), ((lh.x + rh.x)/2))

        # === Posture Detections
        collapsed = torso_height < 0.15 or abs(shoulder_angle - hip_angle) > 25
        sitting = (lh.y - ls.y) < 0.2 and abs(lh.y - rh.y) < 0.05 and abs(lh.x - rh.x) > 0.1
        lying_flat = abs(ls.y - lh.y) < 0.1 and abs(rs.y - rh.y) < 0.1 and torso_height < 0.12
        waving = (lw.y < nose.y and abs(le.x - lw.x) > 0.1) or (rw.y < nose.y and abs(re.x - rw.x) > 0.1)
        hands_raised = (lw.y < nose.y and rw.y < nose.y)
        running_like = 40 < abs(body_tilt) < 75 and abs(le.y - re.y) > 0.1

        text = None

        # === Temporal Collapse Alert
        if collapsed and check_duration(key, collapse_timestamps, threshold=3):
            text = "🩺 Collapsed >3s (Injured)"
        elif lying_flat:
            text = "🛌 Lying Flat"
        elif sitting:
            text = "🪑 Sitting"
        elif waving and check_duration(key, waving_buffer, threshold=1.5):
            text = "👋 Waving Detected"
        elif hands_raised:
            text = "🙋 Hands Raised"
        elif running_like:
            text = "🏃 Running"

        if text:
            cv2.putText(frame, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Save all current states for multi-modal logic
        posture_status[key] = {
            'hands_raised': hands_raised,
            'running': running_like,
            'collapsed': collapsed,
            'center_x': (x1 + x2) // 2
        }

    return frame


# === Thermal Processing ===
def simulate_thermal_effect(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.applyColorMap(norm, colormap)

def apply_heat_overlay(thermal, frame, boxes, alpha=0.9):
    for r in boxes:
        for box in r.boxes:
            if int(box.cls[0]) == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                roi = frame[y1:y2, x1:x2]
                if roi.size == 0: continue
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, 11, 2)
                kernel = np.ones((3, 3), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                heat = cv2.applyColorMap(gray, colormap)
                blended = cv2.addWeighted(thermal[y1:y2, x1:x2], 1 - alpha, heat, alpha, 0)
                blended = cv2.bitwise_and(blended, blended, mask=mask)
                bg = cv2.bitwise_and(thermal[y1:y2, x1:x2], thermal[y1:y2, x1:x2], mask=cv2.bitwise_not(mask))
                thermal[y1:y2, x1:x2] = cv2.add(bg, blended)
    return thermal

def thermal_imaging(frame, humans, fires):
    thermal = simulate_thermal_effect(frame)
    thermal = apply_heat_overlay(thermal, frame, humans)
    thermal = apply_heat_overlay(thermal, frame, fires)
    thermal_history.append(thermal)
    return np.mean(thermal_history, axis=0).astype(np.uint8)

def create_temperature_bar(h):
    gradient = np.linspace(255, 0, h, dtype=np.uint8)[:, None]
    bar = np.repeat(gradient, 20, axis=1)
    return cv2.applyColorMap(bar, colormap)

def add_temperature_scale(thermal):
    h, w, _ = thermal.shape
    bar = create_temperature_bar(h)
    thermal[:, w - 30:w - 10] = bar
    cv2.putText(thermal, f'{temp_max}C', (w - 70, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
    cv2.putText(thermal, f'{temp_min}C', (w - 70, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    return thermal

# === MiDaS Depth Estimation ===
def process_depth_frame():
    ret, frame = cap_depth.read()
    if not ret: return None
    resized = cv2.resize(frame, (256, 256))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    input_tensor = transform(Image.fromarray(rgb)).unsqueeze(0)
    with torch.no_grad():
        pred = midas(input_tensor)
        pred = torch.nn.functional.interpolate(pred.unsqueeze(1), size=(480, 640), mode="bicubic", align_corners=False).squeeze()
    depth = pred.cpu().numpy()
    norm = 255 * (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)
    return cv2.applyColorMap(norm.astype(np.uint8), custom_colormap)

# === Drawing Crowd Zones ===
def draw_zones(frame):
    h, w, _ = frame.shape
    cv2.line(frame, (w//3, 0), (w//3, h), (255,255,255), 2)
    cv2.line(frame, (2*w//3, 0), (2*w//3, h), (255,255,255), 2)

def draw_counts(frame, l, c, r):
    h, w, _ = frame.shape
    zones = [(l, (10, 45)), (c, (w//3 + 10, 45)), (r, (2*w//3 + 10, 45))]
    for count, (x, y) in zones:
        color = (0,255,0) if count < 5 else (0,0,255)
        cv2.rectangle(frame, (x-10, y-30), (x+150, y+10), color, -1)
        cv2.putText(frame, f"Count: {count}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

def smooth(data):
    return savgol_filter(data, 7, 3) if len(data) >= 7 else data

def update_graph():
    ax.clear()
    ax.plot(smooth(left_counts), label='Left', color='blue')
    ax.plot(smooth(centre_counts), label='Centre', color='green')
    ax.plot(smooth(right_counts), label='Right', color='red')
    ax.plot(smooth(fire_intensity), label='Fire', color='orange')
    ax.set_title("Crowd & Fire Intensity")
    ax.legend()
    plt.pause(0.01)
# === Logging & Counters ===
csv_file = open('detection_log.csv', mode='w', newline='')
csv_writer = csv.writer(csv_file)
csv_writer.writerow(['Timestamp', 'Left', 'Centre', 'Right', 'Fire'])

left_counts = deque(maxlen=50)
centre_counts = deque(maxlen=50)
right_counts = deque(maxlen=50)
fire_intensity = deque(maxlen=20)
thermal_history = deque(maxlen=5)
fire_confirm_buffer = deque(maxlen=3)

plt.ion()
fig, ax = plt.subplots()
colormaps = [cv2.COLORMAP_INFERNO, cv2.COLORMAP_JET, cv2.COLORMAP_RAINBOW]
colormap_index = 0
colormap = colormaps[colormap_index]
temp_min, temp_max = 20, 45

# === Map + Time Init ===
map_frame = generate_map_image()
last_map_refresh = time.time()

# === Main Surveillance Loop ===
while cap_yolo.isOpened():
    frame_start = time.time()

    ret1, frame_yolo = cap_yolo.read()
    ret2, frame_thermal = cap_thermal.read()
    if not ret1 or not ret2:
        print("❌ Camera feed error. Exiting...")
        break

    # === Manual Night Vision Toggle (Green IR Style) ===
    if night_vision_enabled:
        frame_yolo = apply_green_night_vision(frame_yolo)
        cv2.putText(frame_yolo, "🟢 Night Vision Active (N to toggle)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # === YOLOv8 Detection ===
    min_conf = 0.5
    human_results = human_model.predict(frame_yolo, classes=0, conf=min_conf, device='cpu')[0]
    fire_results = fire_model.predict(frame_yolo, conf=min_conf, device='cpu')[0]

    # === Injury Detection ===
    frame_yolo = run_blazepose_on_yolo_detections(frame_yolo, human_results.boxes)

    # === Draw Bounding Boxes ===
    for box in human_results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame_yolo, (x1, y1), (x2, y2), (0, 255, 255), 2)

    # === Crowd Zone Counting ===
    left = centre = right = 0
    for box in human_results.boxes:
        x1, _, x2, _ = map(int, box.xyxy[0])
        cx = (x1 + x2) // 2
        if cx < frame_yolo.shape[1] // 3:
            left += 1
        elif cx > 2 * frame_yolo.shape[1] // 3:
            right += 1
        else:
            centre += 1

    # === Fire Detection Buffering ===
    fire_confirm_buffer.append(len(fire_results.boxes) > 0)
    confirmed_fire = fire_confirm_buffer.count(True) >= 2

    # === Append Graph Data ===
    left_counts.append(left)
    centre_counts.append(centre)
    right_counts.append(right)
    fire_intensity.append(int(confirmed_fire))
    csv_writer.writerow([datetime.now(), left, centre, right, int(confirmed_fire)])

    draw_zones(frame_yolo)
    draw_counts(frame_yolo, left, centre, right)
    update_graph()


    # === Process Thermal + Depth Views ===
    thermal = thermal_imaging(frame_thermal, [human_results], [fire_results])
    thermal = add_temperature_scale(thermal)
    depth = process_depth_frame()
    if depth is None: continue

    # === Refresh Mapbox every 10 seconds ===
    if time.time() - last_map_refresh > 10:
        map_frame = generate_map_image()
        last_map_refresh = time.time()

    # === Grid Display View ===
    grid = np.vstack((np.hstack((frame_yolo, thermal)), np.hstack((depth, map_frame))))
    cv2.imshow("🛰️ ADI Drone | Surveillance System", grid)

    # === Key Controls ===
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("🚨 Quit requested. Exiting...")
        break
    elif key == ord('p'):
        colormap_index = (colormap_index + 1) % len(colormaps)
        colormap = colormaps[colormap_index]
        print(f"🎨 Thermal colormap changed to index {colormap_index}")
    elif key == ord('n'):
        night_vision_enabled = not night_vision_enabled
        print(f"{'🟢' if night_vision_enabled else '🔴'} Night Vision {'ON' if night_vision_enabled else 'OFF'}")
    elif key == 81:  # Left arrow
        heading = (heading - 5) % 360
        print(f"↩️ Heading rotated left to {heading}°")
    elif key == 83:  # Right arrow
        heading = (heading + 5) % 360
        print(f"↪️ Heading rotated right to {heading}°")

    # === Maintain 30 FPS ===
    elapsed = time.time() - frame_start
    time.sleep(max(1./30 - elapsed, 0))

# === Cleanup Resources ===
print("🧹 Releasing camera and closing...")
for cap in [cap_yolo, cap_thermal, cap_depth]:
    cap.release()
csv_file.close()
cv2.destroyAllWindows()
plt.close()
print("✅ ADI Drone system shutdown complete.")