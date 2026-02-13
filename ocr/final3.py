import os
import sys
import numpy as np
import pandas as pd
import cv2
from sklearn.cluster import KMeans

from keras.models import Sequential
from keras.layers import Dense, Input
from keras.optimizers import SGD

DEBUG = True   # True: stampa GT/PRED; False: stampa samo TOTAL (za submit)

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
CSV_PATH = os.path.join(DATA_DIR, "texts.csv")

IMG_SIZE = 28
SEED = 42
rng = np.random.default_rng(SEED)

def distance_metric(true_s: str, pred_s: str) -> int:
    n = min(len(true_s), len(pred_s))
    ham = sum(1 for i in range(n) if true_s[i] != pred_s[i])
    return ham + abs(len(true_s) - len(pred_s))

df = pd.read_csv(CSV_PATH, sep="|")
df["image_path"] = df["image"].apply(lambda x: os.path.join(DATA_DIR, x))

# alphabet = svi karakteri koji se pojavljuju u GT (bez razmaka)
alphabet = sorted({c for s in df["text"].tolist() for c in s if c != " "})
ch2idx = {c: i for i, c in enumerate(alphabet)}
idx2ch = {i: c for c, i in ch2idx.items()}

# =========================================
# GLOBAL THRESHOLD via KMeans (2 clusters)
# =========================================
samples = []
for p in df["image_path"]:
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {p}")
    flat = img.reshape(-1)
    n = min(3000, len(flat))
    idx = rng.choice(len(flat), size=n, replace=False)
    samples.append(flat[idx])

samples = np.concatenate(samples).reshape(-1, 1).astype(np.float32)
km_thr = KMeans(n_clusters=2, random_state=SEED, n_init=5, max_iter=50)
km_thr.fit(samples)
centers = np.sort(km_thr.cluster_centers_.reshape(-1))
thr = float(0.5 * (centers[0] + centers[1]))

# =========================================
# SEGMENTATION
# =========================================
def binarize(gray: np.ndarray) -> np.ndarray:
    # text bright -> 1
    return ((gray.astype(np.float32) > thr).astype(np.uint8) * 255)

def segment_boxes(bin_img: np.ndarray):
    contours, _ = cv2.findContours(bin_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = bin_img.shape
    img_area = h * w

    boxes = []
    for c in contours:
        x, y, ww, hh = cv2.boundingRect(c)
        area = cv2.contourArea(c)

        # blagi filter da ostanu tacke/zarezi
        if area < 0.00003 * img_area:
            continue

        boxes.append((x, y, ww, hh, float(area)))

    boxes.sort(key=lambda b: b[0])
    return boxes

def extract_rois(gray: np.ndarray, boxes):
    rois = []
    for (x, y, w, h, _) in boxes:
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        roi = (roi.astype(np.float32) > thr).astype(np.float32)  # 0/1
        rois.append(roi)
    return rois

def x_distances(boxes):
    d = []
    for i in range(len(boxes) - 1):
        x, y, w, h, _ = boxes[i]
        x2, y2, w2, h2, _ = boxes[i+1]
        d.append(float(x2 - (x + w)))
    return d

# =========================================
# SPACE FLAGS from GT (between gt_chars)
# =========================================
def gt_space_flags(gt: str):
    """
    Vraca:
      gt_chars: lista karaktera bez razmaka
      flags: lista duzine len(gt_chars)-1 gde je True ako je izmedju ta 2 karaktera bio razmak u GT.
    """
    gt_chars = [c for c in gt if c != " "]
    flags = []

    i_char = 0
    prev_was_char = False

    # prodji kroz original string i vidi da li je posle char-a bio space pre sledeceg char-a
    pending_space = False
    for c in gt:
        if c == " ":
            if prev_was_char:
                pending_space = True
            continue
        # c je karakter (ne space)
        if not prev_was_char:
            # prvi char
            prev_was_char = True
        else:
            # prelaz sa prethodnog char-a na ovaj char:
            flags.append(pending_space)
        pending_space = False
        i_char += 1

    # flags treba da bude len(gt_chars)-1
    if len(flags) != max(0, len(gt_chars) - 1):
        # fallback (ne bi trebalo)
        flags = [False] * max(0, len(gt_chars) - 1)

    return gt_chars, flags

# =========================================
# BUILD CHAR TRAIN SET + GAP TRAIN SET
# =========================================
X_train = []
y_train = []

gap_vals = []
gap_is_space = []

skipped = 0

for row in df.itertuples(index=False):
    gray = cv2.imread(row.image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Cannot read image: {row.image_path}")

    b = binarize(gray)
    boxes = segment_boxes(b)

    gt_chars, flags = gt_space_flags(row.text)

    # mora da se poklopi broj segmentiranih ROI sa brojem karaktera (bez razmaka)
    if len(boxes) != len(gt_chars):
        skipped += 1
        continue

    rois = extract_rois(gray, boxes)

    # char training
    for roi, ch in zip(rois, gt_chars):
        X_train.append(roi.flatten().astype(np.float32))
        y_train.append(ch2idx[ch])

    # gap training
    gaps = x_distances(boxes)
    if len(gaps) == len(flags):
        for g, f in zip(gaps, flags):
            gap_vals.append(float(g))
            gap_is_space.append(bool(f))

X_train = np.array(X_train, dtype=np.float32)
y_train = np.array(y_train, dtype=np.int32)
if X_train.shape[0] == 0:
    raise RuntimeError("Nema trening uzoraka (segmentacija ne matchuje GT).")

Y_train = np.eye(len(alphabet), dtype=np.float32)[y_train]

# =========================================
# CHAR MODEL (vežbe stil)
# =========================================
model = Sequential()
model.add(Input(shape=(IMG_SIZE * IMG_SIZE,)))
model.add(Dense(128, activation="sigmoid"))
model.add(Dense(len(alphabet), activation="sigmoid"))

opt = SGD(learning_rate=0.01, momentum=0.9)
model.compile(optimizer=opt, loss="mean_squared_error")
model.fit(X_train, Y_train, epochs=3000, batch_size=1, shuffle=False, verbose=0)

# =========================================
# LEARN ONE GLOBAL THRESHOLD for spaces (super simple)
# =========================================
def learn_space_threshold(gaps, labels):
    # labels: True=space, False=no-space
    if len(gaps) == 0:
        return 1e9  # nikad space

    gaps = np.array(gaps, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)

    uniq = np.unique(gaps)
    if len(uniq) == 1:
        return float(uniq[0]) + 0.5

    # kandidat pragova: sredine izmedju sortiranih distanci
    uniq_sorted = np.sort(uniq)
    candidates = (uniq_sorted[:-1] + uniq_sorted[1:]) * 0.5

    best_thr = float(candidates[0])
    best_err = 10**9

    for t in candidates:
        pred = (gaps > t).astype(np.int32)  # veci gap => space
        err = int(np.sum(pred != labels))
        if err < best_err:
            best_err = err
            best_thr = float(t)

    return best_thr

SPACE_THR = learn_space_threshold(gap_vals, gap_is_space)

# =========================================
# PREDICT full strings using learned SPACE_THR
# =========================================
total = 0

for row in df.itertuples(index=False):
    gray = cv2.imread(row.image_path, cv2.IMREAD_GRAYSCALE)
    b = binarize(gray)
    boxes = segment_boxes(b)
    rois = extract_rois(gray, boxes)

    X = np.array([r.flatten().astype(np.float32) for r in rois], dtype=np.float32)
    probs = model.predict(X, verbose=0)
    pred_idx = np.argmax(probs, axis=1)
    pred_chars = [idx2ch[int(i)] for i in pred_idx]

    gaps = x_distances(boxes)

    pred_text = ""
    if len(pred_chars) > 0:
        pred_text = pred_chars[0]
        for i in range(1, len(pred_chars)):
            if i-1 < len(gaps) and gaps[i-1] > SPACE_THR:
                pred_text += " "
            pred_text += pred_chars[i]

    dist = distance_metric(row.text, pred_text)
    total += dist

    if DEBUG:
        print("----------------------------------------")
        print(row.image)
        print(f"GT:   {row.text!r}")
        print(f"PRED: {pred_text!r}")
        print(f"Distance: {dist}")
        print("----------------------------------------")

if not DEBUG:
    # za submit mora samo broj
    print(total)
else:
    print("\nTOTAL DISTANCE:", total)
    print("Alphabet size:", len(alphabet))
    print("Train samples (chars):", len(X_train))
    print("Skipped images in training due to mismatch:", skipped)
    print("Learned SPACE_THR:", SPACE_THR)
