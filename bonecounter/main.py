import os
import sys
import time
import cv2
import numpy as np
import pandas as pd

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
CSV_PATH = os.path.join(DATA_DIR, "count.csv")
PRODUCTION_MODE = True

def normalize_columns(df: pd.DataFrame):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


class BoneCounter:
    def __init__(
        self,
        step=2,
        scale=0.5,
        diff_thr=14,
        ema_alpha=0.05,
        start_excess=0.020,
        end_excess=0.008,
        peak_min=0.020,
        cooldown=4,
        max_event_len=12,
        bright_thr=0.008,
        use_hough=True,
    ):
        self.step = int(step)
        self.scale = float(scale)
        self.diff_thr = int(diff_thr)
        self.ema_alpha = float(ema_alpha)
        self.start_excess = float(start_excess)
        self.end_excess = float(end_excess)
        self.peak_min = float(peak_min)
        self.cooldown = int(cooldown)
        self.max_event_len = int(max_event_len)
        self.bright_thr = float(bright_thr)
        self.use_hough = bool(use_hough)

        self.kernel = np.ones((3, 3), np.uint8)

        self.hog = cv2.HOGDescriptor(
            _winSize=(64, 64),
            _blockSize=(16, 16),
            _blockStride=(8, 8),
            _cellSize=(8, 8),
            _nbins=9,
        )

    def _verify_event(self, frame_bgr):
        h, w = frame_bgr.shape[:2]

        # bottom-center patch
        y0, y1 = int(h * 0.62), int(h * 0.92)
        x0, x1 = int(w * 0.35), int(w * 0.65)
        patch = frame_bgr[y0:y1, x0:x1]
        if patch.size == 0:
            return True  # fail-open

        # Bright/contrast cue
        mx = patch.max(axis=2).astype(np.int16)
        mn = patch.min(axis=2).astype(np.int16)
        contrast = mx - mn
        bright_mask = (mx > 215) & (contrast > 25)
        bright_frac = float(bright_mask.mean())

        # HOG stats
        g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)
        feat = self.hog.compute(g).flatten()
        hog_max = float(np.max(feat))
        hog_std = float(np.std(feat))

        circle_found = False
        if self.use_hough and bright_frac > (self.bright_thr * 0.7):
            gg = cv2.medianBlur(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), 5)
            circles = cv2.HoughCircles(
                gg,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=20,
                param1=120,
                param2=18,
                minRadius=6,
                maxRadius=30,
            )
            circle_found = circles is not None

        # Accept if flash OR ring+texture
        if bright_frac >= self.bright_thr:
            return True
        if circle_found and (hog_max > 0.35 or hog_std > 0.10):
            return True
        return False

    def count_video(self, video_path, debug=False):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return (0, 0.0) if debug else 0

        prev_gray = None
        baseline = None

        in_event = False
        best_score = 0.0
        best_frame = None
        event_len = 0

        cooldown_left = 0
        count = 0
        max_score_seen = 0.0

        while True:
            # fast skipping
            for _ in range(self.step - 1):
                if not cap.grab():
                    cap.release()
                    return (count, max_score_seen) if debug else count

            ret, frame = cap.read()
            if not ret:
                break

            if self.scale != 1.0:
                frame = cv2.resize(
                    frame, (0, 0),
                    fx=self.scale, fy=self.scale,
                    interpolation=cv2.INTER_AREA
                )

            h, w = frame.shape[:2]

            # motion ROI (position of the dog)
            y0, y1 = int(h * 0.55), int(h * 0.93)
            x0, x1 = int(w * 0.30), int(w * 0.70)
            roi = frame[y0:y1, x0:x1]
            if roi.size == 0:
                continue

            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            if prev_gray is None:
                prev_gray = gray
                continue

            #frame differencing
            diff = cv2.absdiff(prev_gray, gray)
            prev_gray = gray

            _, th = cv2.threshold(diff, self.diff_thr, 255, cv2.THRESH_BINARY)
            th = cv2.morphologyEx(th, cv2.MORPH_OPEN, self.kernel, iterations=1)
            ratio = float(cv2.countNonZero(th)) / float(th.size)

            # EMA baseline
            if baseline is None:
                baseline = ratio
            else:
                baseline = (1.0 - self.ema_alpha) * baseline + self.ema_alpha * ratio

            score = ratio - baseline
            if score > max_score_seen:
                max_score_seen = score

            if cooldown_left > 0:
                cooldown_left -= 1

            # event start
            if not in_event:
                if cooldown_left == 0 and score >= self.start_excess:
                    in_event = True
                    best_score = score
                    best_frame = frame.copy()
                    event_len = 1
            else:
                event_len += 1
                if score > best_score:
                    best_score = score
                    best_frame = frame.copy()

                # event end
                if score <= self.end_excess or event_len >= self.max_event_len:
                    if best_score >= self.peak_min and best_frame is not None:
                        if self._verify_event(best_frame):
                            count += 1
                            cooldown_left = self.cooldown

                    in_event = False
                    best_score = 0.0
                    best_frame = None
                    event_len = 0

        cap.release()
        return (count, max_score_seen) if debug else count

#global mapping for all videos
def apply_calibration(raw_count, a, b):
    return int(max(0, round(a * raw_count + b)))

#used ai to help me with finding best calibration
def fit_calibration(raw_preds, trues):
    best_mae = 1e9
    best_a, best_b = 0.5, 2.0
    raw = np.array(raw_preds, dtype=float)
    gt = np.array(trues, dtype=float)

    for a in np.linspace(0.30, 0.80, 101):
        for b in np.linspace(0.0, 4.0, 81):
            adj = np.rint(a * raw + b)
            adj = np.clip(adj, 0, None)
            mae = float(np.mean(np.abs(adj - gt)))
            if mae < best_mae:
                best_mae = mae
                best_a, best_b = float(a), float(b)

    return best_mae, best_a, best_b


def main():
    #ubrzavanje izvrsenja
    step = 3
    scale = 0.5
    debug = False
    show_raw = False
    fit_calib_flag = False
    # calib_a = 0.5
    # calib_b = 2.0
    calib_a = 0.3
    calib_b = 2.6
    #using hough circles for verification
    no_hough = False

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"count.csv not found at: {CSV_PATH}")

    df = normalize_columns(pd.read_csv(CSV_PATH))
    if "video" not in df.columns or "count" not in df.columns:
        raise ValueError("count.csv must contain columns 'video' and 'count'.")

    bc = BoneCounter(step=step, scale=scale, use_hough=(not no_hough))

    raw_preds, trues = [], []
    start_time = time.time()

    # raw predictions
    for _, row in df.iterrows():
        vid = str(row["video"]).strip()
        true_val = int(row["count"])
        video_path = os.path.join(DATA_DIR, vid if vid.endswith(".mp4") else (vid + ".mp4"))

        if debug:
            raw, max = bc.count_video(video_path, debug=True)
            print(f"{vid}: raw={raw:2d}  actual={true_val:2d}  max_score={max:.4f}")
        else:
            raw = bc.count_video(video_path, debug=False)

        raw_preds.append(int(raw))
        trues.append(true_val)

    # fit calibration
    if fit_calib_flag:
        best_mae, calib_a, calib_b = fit_calibration(raw_preds, trues)

        if not PRODUCTION_MODE:
            print("=" * 50)
            print(f"Fitted calibration: a={calib_a:.3f}, b={calib_b:.3f}, MAE={best_mae:.3f}")
            print("=" * 50)

    #apply + report
    preds = []
    for i, row in enumerate(df.itertuples(index=False)):
        vid = str(getattr(row, "video")).strip()
        gt = int(getattr(row, "count"))
        raw = raw_preds[i]
        pred = apply_calibration(raw, calib_a, calib_b)
        preds.append(pred)

        if PRODUCTION_MODE:
            continue
        elif show_raw:
            print(f"{vid}: raw={raw:2d}  predicted={pred:2d}  actual={gt:2d}")
        else:
            print(f"{vid}: predicted={pred:2d}  actual={gt:2d}")

    preds = np.array(preds, dtype=np.float32)
    trues = np.array(trues, dtype=np.float32)
    mae = float(np.mean(np.abs(preds - trues)))
    exe_time = time.time() - start_time

    if not PRODUCTION_MODE:
        print("=" * 50)
        print(f"MAE: {mae:.1f}")
        print(f"Total runtime: {exe_time:.2f}s")
        print("=" * 50)
    else:
        print(f"{mae:.1f}")


if __name__ == "__main__":
    main()
