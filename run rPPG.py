import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.fftpack import fft, fftfreq
from scipy.stats import skew, kurtosis
import joblib  # dùng để load mô hình
import time
import matplotlib.pyplot as plt

# Load mô hình dự đoán huyết áp đã huấn luyện
model = joblib.load("blood_pressure_model.pkl")  # bạn cần huấn luyện và lưu mô hình trước

duration = 10
fs = 30

cap = cv2.VideoCapture(0)
mp_face = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.6)
r_values, g_values, b_values = [], [], []

start_time = time.time()
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_face.process(rgb_frame)

    if results.detections:
        box = results.detections[0].location_data.relative_bounding_box
        x1 = max(int(box.xmin * w), 0)
        y1 = max(int(box.ymin * h), 0)
        x2 = min(int((box.xmin + box.width) * w), w)
        y2 = min(int((box.ymin + box.height) * h), h)
        roi_top = max(y1 - int(0.2 * (y2 - y1)), 0)

        roi = frame[roi_top:y2, x1:x2]
        if roi.size > 0:
            r_values.append(np.mean(roi[:, :, 2]))
            g_values.append(np.mean(roi[:, :, 1]))
            b_values.append(np.mean(roi[:, :, 0]))

        cv2.rectangle(frame, (x1, roi_top), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord("q") or time.time() - start_time >= duration:
        break

cap.release()
cv2.destroyAllWindows()

# === Trích xuất tín hiệu rPPG ===
rgb = np.array([r_values, g_values, b_values])
rgb_norm = rgb / np.mean(rgb, axis=1, keepdims=True)
rgb_zero = rgb_norm - np.mean(rgb_norm, axis=1, keepdims=True)
A = np.array([[1, -1, 0], [0, 1, -1]])
S = A @ rgb_zero
s1, s2 = S[0], S[1]
rppg_signal = s1 - (np.std(s1) / np.std(s2)) * s2

# === Lọc và trích đặc trưng ===
b, a = butter(3, [0.7 / (fs / 2), 4.0 / (fs / 2)], btype="bandpass")
filtered = filtfilt(b, a, rppg_signal)
N = len(filtered)
freqs = fftfreq(N, d=1 / fs)
fft_vals = np.abs(fft(filtered))
valid = (freqs >= 0.7) & (freqs <= 4.0)
peak_freq = freqs[valid][np.argmax(fft_vals[valid])]
bpm = peak_freq * 60
spectral_centroid = np.sum(freqs[valid] * fft_vals[valid]) / np.sum(fft_vals[valid])

# === Tạo đặc trưng ===
features = np.array([
    np.mean(filtered),
    np.std(filtered),
    skew(filtered),
    kurtosis(filtered),
    np.ptp(filtered),
    np.mean(filtered ** 2),
    peak_freq,
    bpm,
    spectral_centroid,
]).reshape(1, -1)

# === Dự đoán huyết áp ===
sbp_dbp = model.predict(features)[0]
# Tên các đặc trưng tương ứng
feature_names = [
    "Giá trị trung bình",
    "Độ lệch chuẩn",
    "Độ lệch phân bố (Skewness)",
    "Độ nhọn phân bố (Kurtosis)",
    "Độ giao động cực đại (Peak-to-Peak)",
    "Công suất tín hiệu (Signal Power)",
    "Tần số đỉnh (Peak Frequency)",
    "Nhịp tim (BPM)",
    "Trọng tâm phổ (Spectral Centroid)"
]

# In ra từng đặc trưng
print("Đặc trưng rPPG trích xuất:")
for name, value in zip(feature_names, features[0]):
    print(f"{name}: {value:.4f}")
print(f" Huyết áp dự đoán: SBP = {sbp_dbp[0]:.1f} mmHg, DBP = {sbp_dbp[1]:.1f} mmHg")

# === Vẽ tín hiệu ===
time_arr = np.arange(N) / fs
plt.figure(figsize=(12, 4))
plt.plot(time_arr, filtered)
plt.xlabel("Thời gian (s)")
plt.ylabel("Biên độ")
plt.title("Tín hiệu rPPG sau lọc (POS + Bandpass)")
plt.grid(True)
plt.tight_layout()
plt.show()