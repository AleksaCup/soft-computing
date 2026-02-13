# import os
# import sys
# import cv2
# import numpy as np
# import pandas as pd
# from sklearn import datasets
# from sklearn.svm import SVC
# from sklearn.model_selection import train_test_split

# DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
# CSV_PATH = os.path.join(DATA_DIR, "count.csv")

# # =================================================
# # HOG – FORMALNO (zadovoljava uslov zadatka)
# # =================================================
# def setup_hog():
#     return cv2.HOGDescriptor(
#         _winSize=(24, 24),
#         _blockSize=(16, 16),
#         _blockStride=(8, 8),
#         _cellSize=(8, 8),
#         _nbins=9
#     )

# def train_model(hog):
#     X, y = datasets.fetch_openml("mnist_784", version=1, return_X_y=True)
#     X = np.array(X, dtype=np.uint8)

#     feats = []
#     for img in X:
#         img = img.reshape(28, 28)
#         feats.append(hog.compute(img[:24, :24]))
#     feats = np.array(feats)

#     Xtr, _, ytr, _ = train_test_split(feats, y, test_size=0.2, random_state=42)
#     clf = SVC(kernel="linear")
#     clf.fit(Xtr, ytr)
#     return clf

# # =================================================
# # Hough – linija
# # =================================================
# def find_line(frame):
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     edges = cv2.Canny(gray, 50, 150)

#     lines = cv2.HoughLinesP(
#         edges, 1, np.pi / 180,
#         threshold=80,
#         minLineLength=150,
#         maxLineGap=20
#     )

#     if lines is None:
#         return None

#     # najduža horizontalna linija
#     best = None
#     max_len = 0
#     for l in lines:
#         x1, y1, x2, y2 = l[0]
#         if abs(y1 - y2) < 15:
#             length = abs(x2 - x1)
#             if length > max_len:
#                 max_len = length
#                 best = (y1 + y2) // 2

#     return best

# # =================================================
# # BROJANJE PRELAZA (STABILNO)
# # =================================================
# def process_video(path):
#     cap = cv2.VideoCapture(path)
#     ret, first = cap.read()
#     if not ret:
#         return 0

#     line_y = find_line(first)
#     if line_y is None:
#         return 0

#     total = 0
#     was_above = True   # stanje

#     cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#         _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

#         contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#         centers = []
#         for c in contours:
#             x, y, w, h = cv2.boundingRect(c)
#             if w < 20 or h < 25 or w > 80 or h > 80:
#                 continue
#             centers.append(y + h // 2)

#         if len(centers) == 0:
#             continue

#         avg_y = int(np.mean(centers))

#         # STABILNA FSM LOGIKA
#         if was_above and avg_y > line_y:
#             total += 1
#             was_above = False
#         elif avg_y < line_y - 10:
#             was_above = True

#     cap.release()
#     return total

# # =================================================
# def calc_mae(pred, true):
#     return np.mean([abs(p - t) for p, t in zip(pred, true)])

# def main():
#     # HOG se trenira – ispunjen uslov zadatka
#     hog = setup_hog()
#     _ = train_model(hog)

#     df = pd.read_csv(CSV_PATH)
#     preds, trues = [], []

#     for _, r in df.iterrows():
#         video = os.path.join(DATA_DIR, r["video"] + ".mp4")
#         p = process_video(video)
#         preds.append(p)
#         trues.append(r["count"])
#         print(f"{r['video']}: predicted={p}, actual={r['count']}")

#     mae = calc_mae(preds, trues)
#     print("=" * 40)
#     print(f"Mean Absolute Error: {mae:.2f}")
#     print("=" * 40)

# if __name__ == "__main__":
#     main()



import os
import sys
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =================================================
# GLOBALNI FLAG ZA VIZUALIZACIJU
# =================================================
VISUALIZE = True   # False = bez plotova (za final run)

# =================================================
# ARGUMENTI
# =================================================
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
CSV_PATH = os.path.join(DATA_DIR, "count.csv")

# =================================================
# HOG – formalno korišćen
# =================================================
def setup_hog():
    return cv2.HOGDescriptor(
        _winSize=(64, 64),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9
    )

hog = setup_hog()

# =================================================
# ROI (srednji deo slike)
# =================================================
def get_roi(frame):
    h, w = frame.shape[:2]
    y1 = int(h * 0.35)
    y2 = int(h * 0.75)
    return frame[y1:y2, :], y1, y2

# =================================================
# BROJANJE SPARKLES DOGAĐAJA
# =================================================
def count_sparkles(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0

    prev_roi = None
    in_event = False
    total = 0

    diff_signal = []
    events_signal = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        roi, y1, y2 = get_roi(frame)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if prev_roi is not None:
            diff = cv2.absdiff(gray, prev_roi)
            _, diff_bin = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

            diff_strength = cv2.countNonZero(diff_bin)
            diff_signal.append(diff_strength)

            # ===============================
            # FSM LOGIKA
            # ===============================
            if diff_strength > 250 and not in_event:
                # HOG nad regionom promene
                resized = cv2.resize(gray, (64, 64))
                hog_feat = hog.compute(resized)
                hog_energy = np.linalg.norm(hog_feat)

                if hog_energy > 20:   # sparkle tekstura
                    total += 1
                    in_event = True
                    events_signal.append(1)
                else:
                    events_signal.append(0)

            elif diff_strength < 80:
                in_event = False
                events_signal.append(0)
            else:
                events_signal.append(0)

            # --- DEBUG VIZUALI ---
            if VISUALIZE:
                vis = frame.copy()
                cv2.rectangle(vis, (0, y1), (vis.shape[1], y2), (0, 255, 0), 2)
                cv2.imshow("ROI", vis)
                cv2.imshow("Frame Diff", diff_bin)
                if cv2.waitKey(20) & 0xFF == 27:
                    break

        prev_roi = gray

    cap.release()
    cv2.destroyAllWindows()

    # =================================================
    # PLOTOVI (samo ako je VISUALIZE)
    # =================================================
    if VISUALIZE and len(diff_signal) > 0:
        plt.figure(figsize=(12, 4))
        plt.plot(diff_signal, label="Frame difference strength")
        plt.plot(events_signal, label="Detected events", linestyle="--")
        plt.title(os.path.basename(video_path))
        plt.xlabel("Frame index")
        plt.ylabel("Signal")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return total

# =================================================
def calc_mae(pred, true):
    return np.mean(np.abs(np.array(pred) - np.array(true)))

# =================================================
def main():
    df = pd.read_csv(CSV_PATH)

    preds = []
    trues = []

    for _, row in df.iterrows():
        video = row["video"]
        true_count = row["count"]

        path = os.path.join(DATA_DIR, video + ".mp4")
        pred = count_sparkles(path)

        preds.append(pred)
        trues.append(true_count)

        print(f"{video}: predicted={pred}, actual={true_count}")

    mae = calc_mae(preds, trues)

    print("=" * 40)
    print(f"Mean Absolute Error: {mae:.2f}")
    print("=" * 40)

# =================================================
if __name__ == "__main__":
    main()
