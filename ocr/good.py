import os
import sys
from time import time
import cv2
import numpy as np
import pandas as pd
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.optimizers import SGD
from sklearn.cluster import KMeans

# =============================
# CONFIG
# =============================
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
CSV_PATH = os.path.join(DATA_DIR, "texts.csv")

PRODUCTION_MODE = False

ALPHABET = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz%,.")

DEBUG_GEOMETRY = True
DEBUG_GEOM_DIR = "debug_geom"

# fallback ratio if KMeans cannot be used
SPACE_RATIO_FALLBACK = 0.75

# =============================
# OCR SYSTEM
# =============================
class OCRSystem:
    def __init__(self, epochs=4000):
        self.epochs = epochs
        self.ann = None
        self.alphabet = ALPHABET

    def load_image(self, path):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        return img

    def preprocess(self, img):
        blur = cv2.GaussianBlur(img, (3, 3), 0)
        _, bin_img = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(bin_img) > 127:
            bin_img = cv2.bitwise_not(bin_img)
        return bin_img

    def extract_regions(self, bin_img):
        # used for TRAINING only (kept as you had it)
        kernel = np.ones((2, 2), np.uint8)
        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel, iterations=1)

        contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w >= 3 and h >= 7:
                roi = bin_img[y:y+h, x:x+w]
                if roi.size > 20:
                    regions.append((x, w, roi))

        regions.sort(key=lambda r: r[0])
        return regions  # (x, w, roi)

    def prepare(self, regions_rois):
        X = []
        for roi in regions_rois:
            X.append((roi / 255.0).flatten())
        return np.array(X, np.float32)

    def create_ann(self):
        return Sequential([
            Input(shape=(784,)),
            Dense(128, activation="sigmoid"),
            Dense(len(self.alphabet), activation="sigmoid")
        ])

    def train_from_data(self, data):
        X, y = [], []

        for img_path, text in data:
            img = self.load_image(img_path)
            bin_img = self.preprocess(img)
            regions = self.extract_regions(bin_img)

            clean_text = "".join(c for c in text if c in self.alphabet)
            if abs(len(regions) - len(clean_text)) > 4:
                continue

            for (_, _, roi), ch in zip(regions, clean_text):
                roi28 = cv2.resize(roi, (28, 28), interpolation=cv2.INTER_AREA)
                X.append((roi28 / 255.0).flatten())
                vec = np.zeros(len(self.alphabet))
                vec[self.alphabet.index(ch)] = 1
                y.append(vec)

        self.ann = self.create_ann()
        self.ann.compile(
            loss="mean_squared_error",
            optimizer=SGD(learning_rate=0.01, momentum=0.9)
        )
        self.ann.fit(
            np.array(X), np.array(y),
            epochs=self.epochs,
            batch_size=1,
            shuffle=True,
            verbose=0
        )

    def predict(self, img_path):
        img = self.load_image(img_path)
        bin_img = self.preprocess(img)

        kernel = np.ones((2, 2), np.uint8)
        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel, iterations=1)

        contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w >= 3 and h >= 7:
                roi = bin_img[y:y+h, x:x+w]
                if roi.size > 20:
                    regions.append((x, y, w, h, roi))

        if not regions:
            return ""

        # --- estimate text direction from centers (green axis) ---
        centers = np.array([[x + w/2.0, y + h/2.0] for x, y, w, h, _ in regions], dtype=np.float32)
        mean = centers.mean(axis=0)

        # PCA via SVD
        _, _, Vt = np.linalg.svd(centers - mean)
        direction = Vt[0].astype(np.float32)
        direction = direction / (np.linalg.norm(direction) + 1e-9)

        # ensure stable left-to-right ordering along direction:
        proj_centers = (centers - mean) @ direction
        order = np.argsort(proj_centers)

        regions = [regions[i] for i in order]
        centers = centers[order]

        # --- ANN prediction in that order ---
        resized = [cv2.resize(r[-1], (28, 28), interpolation=cv2.INTER_AREA) for r in regions]
        preds = self.ann.predict(self.prepare(resized), verbose=0)
        chars = [self.alphabet[int(np.argmax(p))] for p in preds]

        # --- TRUE pixel-based intervals along green axis ---
        normal = np.array([-direction[1], direction[0]], dtype=np.float32)

        intervals = []    # (start, end) along direction
        thicknesses = []  # thickness along normal (for I/1 robustness)

        for (x, y, w, h, roi) in regions:
            ys, xs = np.where(roi > 0)
            if len(xs) == 0:
                # if empty, fallback to bbox corners
                pts = np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=np.float32)
            else:
                pts = np.column_stack([xs + x, ys + y]).astype(np.float32)

            proj = pts @ direction
            ortho = pts @ normal

            intervals.append((float(proj.min()), float(proj.max())))
            thicknesses.append(float(ortho.max() - ortho.min()))

        # --- gaps = start(next) - end(prev)  (YOUR red distance) ---
        gaps = []
        for i in range(len(intervals) - 1):
            g = intervals[i+1][0] - intervals[i][1]
            gaps.append(max(0.0, float(g)))  # clip overlaps to 0 for clustering stability

        # --- robust scale (avoid thin I breaking threshold) ---
        med_t = float(np.median(thicknesses)) if thicknesses else 1.0
        good_t = [t for t in thicknesses if t >= 0.55 * med_t]
        scale = float(np.median(good_t)) if good_t else med_t
        if scale < 1e-6:
            scale = 1.0

        # --- decide spaces (KMeans like practicals) ---
        spaces = [False] * len(gaps)
        if len(gaps) >= 2 and np.std(gaps) > 1e-6:
            Xg = np.array(gaps, dtype=np.float32).reshape(-1, 1)
            km = KMeans(n_clusters=2, random_state=0, n_init="auto")
            km.fit(Xg)
            big_cluster = int(np.argmax(km.cluster_centers_))
            spaces = [int(lbl) == big_cluster for lbl in km.labels_]
        else:
            # fallback simple ratio
            spaces = [g > SPACE_RATIO_FALLBACK * scale for g in gaps]

        # --- punctuation safety (don’t insert space before , .) ---
        for i in range(len(spaces)):
            nxt = chars[i+1]
            if nxt in [",", "."]:
                spaces[i] = False

        # --- build RAW ---
        out = chars[0] if chars else ""
        for i in range(1, len(chars)):
            if spaces[i-1]:
                out += " "
            out += chars[i]

        if DEBUG_GEOMETRY:
            draw_pixel_geometry_debug(
                img_gray=img,
                regions=regions,
                mean=mean,
                direction=direction,
                normal=normal,
                intervals=intervals,
                gaps=gaps,
                spaces=spaces,
                chars=chars,
                scale=scale,
                img_path=img_path
            )

        return out


# =============================
# DEBUG DRAWING (green axis + yellow normals + red gaps)
# =============================
def draw_pixel_geometry_debug(
    img_gray,
    regions,
    mean,
    direction,
    normal,
    intervals,
    gaps,
    spaces,
    chars,
    scale,
    img_path
):
    os.makedirs(DEBUG_GEOM_DIR, exist_ok=True)
    img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    # draw character boxes + labels
    for (x, y, w, h, _), ch in zip(regions, chars):
        cv2.rectangle(img, (int(x), int(y)), (int(x+w), int(y+h)), (0, 255, 0), 1)
        cv2.putText(img, ch, (int(x), int(y) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    # green axis line
    p1 = mean - 600 * direction
    p2 = mean + 600 * direction
    cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 255, 0), 1)

    # for each boundary: draw yellow normal + gap red line between boundaries
    for i in range(len(intervals) - 1):
        end_prev = intervals[i][1]
        start_next = intervals[i+1][0]

        # boundary points on axis in image coords
        A = mean + end_prev * direction
        B = mean + start_next * direction

        # yellow normals at A and B
        for P in [A, B]:
            n1 = P - 20 * normal
            n2 = P + 20 * normal
            cv2.line(img, (int(n1[0]), int(n1[1])), (int(n2[0]), int(n2[1])), (0, 255, 255), 1)

        # red (space) / green (no space) gap segment
        color = (0, 0, 255) if spaces[i] else (0, 180, 0)
        cv2.line(img, (int(A[0]), int(A[1])), (int(B[0]), int(B[1])), color, 2)

        # gap label
        mid = (A + B) * 0.5
        txt = f"{gaps[i]:.1f} / s={scale:.1f}"
        cv2.putText(img, txt, (int(mid[0]), int(mid[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    cv2.imwrite(os.path.join(DEBUG_GEOM_DIR, os.path.basename(img_path)), img)


# =============================
# NORMALIZATION (keep yours)
# =============================
def normalize_spacing(text: str) -> str:
    if not text:
        return text

    def char_type(c):
        if c.isdigit():
            return "D"
        if c in ",.":
            return "P"
        if c == "I":
            return "R"
        if c.isalpha():
            return "L"
        return "O"

    raw_tokens = text.split()
    fixed_tokens = []

    for tok in raw_tokens:
        if len(tok) <= 1:
            fixed_tokens.append(tok)
            continue

        cur = tok[0]
        parts = []
        for i in range(1, len(tok)):
            prev = tok[i - 1]
            c = tok[i]
            tp, tc = char_type(prev), char_type(c)

            if (tp == "D" and tc == "D") or \
               (tp == "D" and tc == "P") or \
               (tp == "P" and tc == "D") or \
               (tp == "L" and tc == "L") or \
               (tp == "R" and tc == "R"):
                cur += c
            else:
                parts.append(cur)
                cur = c
        parts.append(cur)

        fixed_tokens.append("".join(parts))

    result = " ".join(fixed_tokens)

    result = result.replace(" ,", ",").replace(" .", ".")
    result = result.replace(", ", ",").replace(". ", ".")

    for unit in ["mg", "kg", "g", "m"]:
        result = result.replace(f" {unit}", unit)

    while "  " in result:
        result = result.replace("  ", " ")

    return result.strip()


# =============================
# DISTANCE
# =============================
def hamming_distance(a, b):
    n = min(len(a), len(b))
    return sum(a[i] != b[i] for i in range(n)) + abs(len(a) - len(b))


# =============================
# MAIN
# =============================
def main():
    start = time()
    df = pd.read_csv(CSV_PATH, sep="|")
    df.columns = [c.strip() for c in df.columns]

    data = []
    for _, row in df.iterrows():
        img_path = os.path.join(DATA_DIR, row["image"])
        data.append((img_path, row["text"]))

    ocr = OCRSystem()
    ocr.train_from_data(data)

    total = 0
    print("\n================ OCR DEBUG =================")
    for img_path, gt in data:
        raw = ocr.predict(img_path)
        pred = normalize_spacing(raw)

        d = hamming_distance(gt, pred)
        total += d

        if not PRODUCTION_MODE:
            print(f"\nFILE: {os.path.basename(img_path)}")
            print(f"RAW  : '{raw}'")
            print(f"PRED : '{pred}'")
            print(f"TRUE : '{gt}'")
            print(f"DIST : {d}")

    print("\n==========================================")
    print(f"TOTAL DISTANCE: {total}")
    print(f"Runtime: {time() - start:.2f}s")
    print(f"Debug images saved to: {DEBUG_GEOM_DIR}/")


if __name__ == "__main__":
    main()
