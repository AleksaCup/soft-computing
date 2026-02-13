import os
import sys
from time import time
import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.optimizers import SGD
from sklearn.cluster import KMeans
import itertools

# =============================
# CONFIG
# =============================
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
CSV_PATH = os.path.join(DATA_DIR, "texts.csv")

PRODUCTION_MODE = False

ALPHABET = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz%,.")

DEBUG_GEOMETRY = True
DEBUG_GEOM_DIR = "debug_geom"

# =============================
# GEOMETRY SPACING CONFIG (RAW WILL INCLUDE SPACES)
# =============================
SPACE_K = 1.2
# Bigger => fewer spaces
# Smaller => more spaces


# =============================
# OCR SYSTEM (UNCHANGED – GOOD OCR) + GEOMETRY SPACING IN PREDICT()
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
        return regions  # list of (x, w, roi)

    def prepare(self, regions_rois):
        X = []
        for roi in regions_rois:
            X.append((roi / 255.0).flatten())
        return np.array(X, np.float32)

    def create_ann(self):
        model = Sequential([
            Input(shape=(784,)),
            Dense(128, activation="sigmoid"),
            Dense(len(self.alphabet), activation="sigmoid")
        ])
        return model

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
        """
        Predict text from an image, INCLUDING geometry-based spaces in the RAW string.
        Spacing is computed along the text direction (PCA projection),
        NOT just X-axis spacing.
        """

        # =========================
        # CONFIGURE SPACING HERE
        # =========================
        SPACE_RATIO = 1.10
        # ↓↓↓
        # decrease  -> MORE spaces
        # increase  -> FEWER spaces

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

        # sort left-to-right initially (stable order)
        regions.sort(key=lambda r: r[0])

        # =========================
        # PCA: estimate text direction
        # =========================
        centers = []
        for x, y, w, h, _ in regions:
            centers.append([x + w / 2, y + h / 2])

        centers = np.array(centers)
        mean = np.mean(centers, axis=0)

        # principal axis
        _, _, Vt = np.linalg.svd(centers - mean)
        direction = Vt[0]

        # =========================
        # PROJECT REGIONS ON TEXT AXIS
        # =========================
        projected = []
        resized_regions = []

        for (x, y, w, h, roi), center in zip(regions, centers):
            proj = np.dot(center - mean, direction)
            projected.append((proj, w))
            resized = cv2.resize(roi, (28, 28), interpolation=cv2.INTER_AREA)
            resized_regions.append(resized)

        # sort by projected position
        order = np.argsort([p for p, _ in projected])
        projected = [projected[i] for i in order]
        resized_regions = [resized_regions[i] for i in order]

        # =========================
        # ANN PREDICTION
        # =========================
        X = self.prepare(resized_regions)
        preds = self.ann.predict(X, verbose=0)
        chars = [self.alphabet[int(np.argmax(p))] for p in preds]

        # =========================
        # TRUE GEOMETRIC SPACING
        # =========================
        rotated_rects = []
        for (x, y, w, h, roi) in regions:
            cnt = np.array([
                [x, y],
                [x+w, y],
                [x+w, y+h],
                [x, y+h]
            ])
            rotated_rects.append(cv2.minAreaRect(cnt))

        gaps = []
        gap_pairs = []

        for i in range(len(rotated_rects) - 1):
            d, pair = rotated_rect_distance(rotated_rects[i], rotated_rects[i+1])
            gaps.append(d)
            gap_pairs.append(pair)

        # cluster gaps like in practicals
        spaces = [False] * len(gaps)
        if len(gaps) >= 2:
            X = np.array(gaps).reshape(-1, 1)
            kmeans = KMeans(n_clusters=2, random_state=0).fit(X)
            big_cluster = np.argmax(kmeans.cluster_centers_)
            spaces = [lbl == big_cluster for lbl in kmeans.labels_]

        # build RAW output
        out = chars[0]
        for i in range(1, len(chars)):
            if spaces[i-1]:
                out += " "
            out += chars[i]

        if DEBUG_GEOMETRY:
            draw_true_spacing_debug(
                img_gray=img,
                rotated_rects=rotated_rects,
                gap_pairs=gap_pairs,
                gaps=gaps,
                spaces=spaces,
                chars=chars,
                img_path=img_path
            )

        return out
    
def draw_true_spacing_debug(img_gray, rotated_rects, gap_pairs, gaps, spaces, chars, img_path):
    os.makedirs(DEBUG_GEOM_DIR, exist_ok=True)
    img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    # draw rotated boxes
    for rect, ch in zip(rotated_rects, chars):
        box = cv2.boxPoints(rect).astype(int)
        cv2.polylines(img, [box], True, (0,255,0), 1)
        cx, cy = map(int, rect[0])
        cv2.putText(img, ch, (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)

    # draw gap measurement
    for i, (pair, dist, is_space) in enumerate(zip(gap_pairs, gaps, spaces)):
        if pair is None:
            continue
        a1, a2, b1, b2 = pair
        color = (0,0,255) if is_space else (0,150,0)

        mid1 = (
            int((float(a1[0]) + float(a2[0])) / 2),
            int((float(a1[1]) + float(a2[1])) / 2)
        )
        mid2 = (
            int((float(b1[0]) + float(b2[0])) / 2),
            int((float(b1[1]) + float(b2[1])) / 2)
        )

        cv2.line(img, mid1, mid2, color, 1)
        cv2.putText(img, f"{dist:.1f}",
                    ((mid1[0]+mid2[0])//2, (mid1[1]+mid2[1])//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    cv2.imwrite(os.path.join(DEBUG_GEOM_DIR, os.path.basename(img_path)), img)



def segment_distance(p1, p2, p3, p4):
    def dot(a, b): return a[0]*b[0] + a[1]*b[1]
    def norm(a): return dot(a, a)

    def clamp(x): return max(0, min(1, x))

    u = p2 - p1
    v = p4 - p3
    w = p1 - p3

    a = norm(u)
    b = dot(u, v)
    c = norm(v)
    d = dot(u, w)
    e = dot(v, w)

    D = a*c - b*b
    sc, sN, sD = D, D, D
    tc, tN, tD = D, D, D

    if D < 1e-8:
        sN = 0.0
        sD = 1.0
        tN = e
        tD = c
    else:
        sN = (b*e - c*d)
        tN = (a*e - b*d)
        if sN < 0:
            sN = 0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c

    if tN < 0:
        tN = 0
        if -d < 0:
            sN = 0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0:
            sN = 0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = (-d + b)
            sD = a

    sc = 0 if abs(sN) < 1e-8 else sN / sD
    tc = 0 if abs(tN) < 1e-8 else tN / tD

    dp = w + sc*u - tc*v
    return np.linalg.norm(dp)

def rotated_rect_distance(rect1, rect2):
    box1 = cv2.boxPoints(rect1)
    box2 = cv2.boxPoints(rect2)

    min_dist = float("inf")
    best_pair = None

    edges1 = list(zip(box1, np.roll(box1, -1, axis=0)))
    edges2 = list(zip(box2, np.roll(box2, -1, axis=0)))

    for (a1, a2), (b1, b2) in itertools.product(edges1, edges2):
        d = segment_distance(
            np.array(a1), np.array(a2),
            np.array(b1), np.array(b2)
        )
        if d < min_dist:
            min_dist = d
            best_pair = (a1, a2, b1, b2)

    return min_dist, best_pair


# =============================
# SPACING CALIBRATION (KEY PART) – NOW IT CLEANS RAW, DOESN’T INVENT SPACES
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

    # keep the spaces from RAW; only fix inside tokens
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

            # merge digit-digit, digit-punct-digit, letter-letter, roman-roman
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

    # punctuation spacing
    result = result.replace(" ,", ",").replace(" .", ".")
    result = result.replace(", ", ",").replace(". ", ".")

    # units
    for unit in ["mg", "kg", "g", "m"]:
        result = result.replace(f" {unit}", unit)

    # collapse multiple spaces
    while "  " in result:
        result = result.replace("  ", " ")

    return result.strip()


# =============================
# DISTANCE
# =============================
def hamming_distance(a, b):
    n = min(len(a), len(b))
    return sum(a[i] != b[i] for i in range(n)) + abs(len(a) - len(b))


def draw_geometry_debug(
    img_gray,
    regions,
    centers,
    projected,
    direction,
    chars,
    space_ratio,
    img_path
):
    os.makedirs(DEBUG_GEOM_DIR, exist_ok=True)

    img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    # ---------- draw bounding boxes + labels ----------
    for (x, y, w, h, _), ch in zip(regions, chars):
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 1)
        cv2.putText(
            img,
            ch,
            (x, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1
        )

    # ---------- draw centers ----------
    for cx, cy in centers:
        cv2.circle(img, (int(cx), int(cy)), 2, (255, 0, 0), -1)

    # ---------- draw PCA text direction ----------
    mean = centers.mean(axis=0)
    d = direction / np.linalg.norm(direction)

    p1 = (int(mean[0] - 300 * d[0]), int(mean[1] - 300 * d[1]))
    p2 = (int(mean[0] + 300 * d[0]), int(mean[1] + 300 * d[1]))

    cv2.line(img, p1, p2, (0, 0, 255), 1)

    # ---------- gap visualization ----------
    widths = [w for _, w in projected]
    median_w = float(np.median(widths)) if widths else 1.0
    threshold = space_ratio * median_w

    for i in range(1, len(regions)):
        (x1, y1, w1, h1, _), (x2, y2, w2, h2, _) = regions[i - 1], regions[i]

        gap = projected[i][0] - projected[i - 1][0]

        # draw gap rectangle
        gx1 = x1 + w1
        gx2 = x2
        if gx2 > gx1:
            gy1 = min(y1, y2)
            gy2 = max(y1 + h1, y2 + h2)
            cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (255, 0, 255), 1)

            label = f"{gap:.1f}/{threshold:.1f}"
            color = (0, 0, 255) if gap > threshold else (0, 128, 0)

            cv2.putText(
                img,
                label,
                (gx1 + 2, gy1 + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1
            )

    out_path = os.path.join(DEBUG_GEOM_DIR, os.path.basename(img_path))
    cv2.imwrite(out_path, img)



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


if __name__ == "__main__":
    main()
