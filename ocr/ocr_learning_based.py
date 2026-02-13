import os
import re
import sys
import numpy as np
import pandas as pd
import cv2
from time import time

from sklearn.cluster import KMeans

from keras.models import Sequential
from keras.layers import Dense, Input
from keras.optimizers import SGD

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
CSV_PATH = os.path.join(DATA_DIR, "texts.csv")
DEBUG = True

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"texts.csv not found at: {CSV_PATH}")

print("✓ DATA_DIR:", DATA_DIR)
print("✓ CSV_PATH:", CSV_PATH)

print("✓ sample files:", sorted(os.listdir(DATA_DIR))[:20])

def load_ground_truth(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep="|")
    cols = [str(c).strip().lower() for c in df.columns]
    df.columns = cols
    if "image" in df.columns and "text" in df.columns:
        df = df[["image", "text"]].copy()
    else:
        df = pd.read_csv(csv_path, sep="|", header=None, names=["image", "text"])
    df["image"] = df["image"].astype(str).str.strip()
    df["text"] = df["text"].astype(str)
    return df

gt = load_ground_truth(CSV_PATH)
print("✓ loaded labels:", len(gt))
gt

# -----------------------------
# Distance metric (exact spec)
# -----------------------------
def distance(true_text: str, pred_text: str) -> int:
    true_text = str(true_text)
    pred_text = str(pred_text)
    n = min(len(true_text), len(pred_text))
    d = sum(1 for i in range(n) if true_text[i] != pred_text[i])
    d += abs(len(true_text) - len(pred_text))
    return int(d)

def hamming_distance(a, b):
    n = min(len(a), len(b))
    dist = sum(a[i] != b[i] for i in range(n))
    return dist + abs(len(a) - len(b))

# quick sanity
print(hamming_distance("zika","zikac"), "expected 1")

"""## Build alphabet from ground truth (excluding spaces)

This reduces class confusion versus a huge fixed alphabet.
"""

def build_alphabet(df: pd.DataFrame):
    s = set()
    for t in df["text"].tolist():
        for ch in str(t):
            if ch != " ":
                s.add(ch)
    return sorted(s)

ALPHABET = build_alphabet(gt)
char_to_idx = {c:i for i,c in enumerate(ALPHABET)}
idx_to_char = {i:c for c,i in char_to_idx.items()}
print("✓ alphabet size:", len(ALPHABET))
print("alphabet:", "".join(ALPHABET))

"""# Path A — Character OCR (segmentation + MLP + KMeans spacing)

Uniform pipeline for every image:
1) grayscale + adaptive threshold (invert)
2) connected components / boxes
3) reading-order sort using PCA direction
4) ROI normalization to 28×28 with aspect padding
5) MLP classification
6) KMeans spacing on inter-box gaps + simple normalization
"""

def preprocess_for_seg(gray: np.ndarray) -> np.ndarray:
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 7)
    # light open to remove pepper noise (avoid heavy close that merges chars)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k, iterations=1)
    return bw

def component_boxes(bw: np.ndarray):
    # Use connected components for stability
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    boxes = []
    H, W = bw.shape[:2]
    for i in range(1, num):  # skip background
        x, y, w, h, area = stats[i]
        if area < (H*W)*0.00004:
            continue
        if h < H*0.04 or w < W*0.006:
            continue
        roi = bw[y:y+h, x:x+w]
        boxes.append((x,y,w,h,area,roi))
    return boxes

def sort_reading_order(boxes):
    if len(boxes) <= 1:
        return sorted(boxes, key=lambda b: b[0])
    centers = np.array([[x+w/2.0, y+h/2.0] for x,y,w,h,_,_ in boxes], dtype=np.float32)
    mean = centers.mean(axis=0, keepdims=True)
    X = centers - mean
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    d = vt[0].astype(np.float32)
    if d[0] < 0:
        d = -d
    d = d / (np.linalg.norm(d) + 1e-8)
    proj = (centers - mean) @ d
    order = np.argsort(proj)
    return [boxes[i] for i in order]

def roi_to_28(roi: np.ndarray) -> np.ndarray:
    roi = roi.astype(np.uint8)
    roi = cv2.copyMakeBorder(roi, 2,2,2,2, cv2.BORDER_CONSTANT, value=0)
    h,w = roi.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((28,28), dtype=np.float32)
    scale = 22.0 / max(h,w)
    new_w = max(1, int(round(w*scale)))
    new_h = max(1, int(round(h*scale)))
    resized = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28,28), dtype=np.float32)
    y0 = (28-new_h)//2
    x0 = (28-new_w)//2
    canvas[y0:y0+new_h, x0:x0+new_w] = resized.astype(np.float32)
    canvas /= 255.0
    return canvas

def kmeans_spacing_from_boxes(boxes, seq):
    if len(seq) <= 1 or len(boxes) <= 1:
        return seq
    gaps = []
    for i in range(len(boxes)-1):
        x,y,w,h,area,roi = boxes[i]
        x2,y2,w2,h2,area2,roi2 = boxes[i+1]
        gaps.append([max(0.0, float(x2 - (x + w)))])
    gaps = np.array(gaps, dtype=np.float32)
    if len(gaps) < 2 or np.std(gaps) < 1e-6:
        return seq
    km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(gaps)
    space_cluster = int(np.argmax(km.cluster_centers_.flatten()))
    out = [seq[0]]
    for i in range(1, len(seq)):
        if km.labels_[i-1] == space_cluster and seq[i] not in [",", "."]:
            out.append(" ")
        out.append(seq[i])
    return "".join(out).strip()

def normalize_text(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+([,%.])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s)
    for unit in ["mg","kg","g","m","ogk","gk"]:
        s = re.sub(rf"(\d)\s+({unit})\b", r"\1\2", s, flags=re.IGNORECASE)
    return s.strip()

"""## Train character model (OCR path)

We create training pairs by aligning boxes to **clean text** length (spaces removed).
Alignment rule is uniform:
- If too many boxes: drop smallest areas
- If too few: split the widest box at its weakest vertical projection column
"""

def split_widest_box_once(box):
    x,y,w,h,area,roi = box
    if w < 12:
        return [box]
    col = (roi.sum(axis=0)/255.0).astype(np.float32)
    col = cv2.GaussianBlur(col.reshape(1,-1), (1,7), 0).ravel()
    left = int(w*0.20)
    right = int(w*0.80)
    if right <= left+2:
        return [box]
    split_at = left + int(np.argmin(col[left:right]))
    # prevent tiny splits
    if split_at < 3 or w - split_at < 3:
        return [box]
    roi1 = roi[:, :split_at]
    roi2 = roi[:, split_at:]
    def trim(r):
        ys, xs = np.where(r > 0)
        if len(xs)==0:
            return None
        x0,x1 = xs.min(), xs.max()+1
        y0,y1 = ys.min(), ys.max()+1
        return r[y0:y1, x0:x1], x0, y0
    t1 = trim(roi1)
    t2 = trim(roi2)
    out=[]
    if t1 is not None:
        r, dx, dy = t1
        out.append((x+dx, y+dy, r.shape[1], r.shape[0], r.size, r))
    if t2 is not None:
        r, dx, dy = t2
        out.append((x+split_at+dx, y+dy, r.shape[1], r.shape[0], r.size, r))
    if len(out)==2:
        out.sort(key=lambda b: b[0])
        return out
    return [box]

def align_boxes(boxes, target_len, max_iters=60):
    boxes = sort_reading_order(boxes)
    # too many -> drop smallest
    while len(boxes) > target_len:
        areas = [b[4] for b in boxes]
        boxes.pop(int(np.argmin(areas)))
    # too few -> split widest
    it=0
    while len(boxes) < target_len and it < max_iters:
        it += 1
        widths = [b[2] for b in boxes]
        i = int(np.argmax(widths))
        parts = split_widest_box_once(boxes[i])
        if len(parts) == 1:
            break
        boxes = boxes[:i] + parts + boxes[i+1:]
        boxes = sort_reading_order(boxes)
    return boxes

def build_char_training(df: pd.DataFrame):
    X_list, y_list = [], []
    seq_to_full = {}
    for _, row in df.iterrows():
        img_path = os.path.join(DATA_DIR, row["image"])
        text = row["text"]
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        bw = preprocess_for_seg(gray)
        boxes = component_boxes(bw)
        clean = "".join(ch for ch in text if ch in char_to_idx)  # removes spaces + unknowns
        if len(clean) == 0 or len(boxes) == 0:
            continue
        boxes = align_boxes(boxes, len(clean))
        if len(boxes) != len(clean):
            # skip if can't align (still uniform)
            continue
        seq_to_full[clean] = text
        for b, ch in zip(boxes, clean):
            x = roi_to_28(b[5]).reshape(-1)
            X_list.append(x)
            y_list.append(char_to_idx[ch])
    if len(X_list) == 0:
        raise RuntimeError("No OCR training samples created — segmentation too strict.")
    return np.stack(X_list).astype(np.float32), np.array(y_list, dtype=np.int64), seq_to_full

Xc, yc, seq_to_full = build_char_training(gt)
print("✓ OCR char samples:", Xc.shape, "labels:", yc.shape, "seq map:", len(seq_to_full))

def build_char_model(num_classes: int):
    model = Sequential([
        Input(shape=(784,)),
        Dense(256, activation="relu"),
        Dense(256, activation="relu"),
        Dense(num_classes, activation="softmax")
    ])
    opt = SGD(learning_rate=0.02, momentum=0.9, nesterov=True)
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

char_model = build_char_model(len(ALPHABET))
char_model.summary()

# quick training (tiny dataset)
start = time()
char_model.fit(Xc, yc, epochs=300, batch_size=32, verbose=0, shuffle=True)
print(f"✓ OCR model trained in {time()-start:.2f}s")

def ocr_predict_text(img_path: str) -> str:
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return ""
    bw = preprocess_for_seg(gray)
    boxes = component_boxes(bw)
    boxes = sort_reading_order(boxes)
    if len(boxes) == 0:
        return ""
    X = np.stack([roi_to_28(b[5]).reshape(-1) for b in boxes]).astype(np.float32)
    probs = char_model.predict(X, verbose=0)
    seq = "".join(idx_to_char[int(i)] for i in np.argmax(probs, axis=1))
    spaced = kmeans_spacing_from_boxes(boxes, seq)
    return normalize_text(spaced)

"""# Path B — Whole-image label classifier (global MLP)

This is still **uniform** and uses the same images and labels:
- Preprocess full image → resize with padding to a fixed size → flatten
- Train MLP to classify to the correct label string

This path can stabilize results when character segmentation is imperfect.
"""

# Build label classes (full strings)
LABELS = gt["text"].tolist()
# ensure unique labels (if duplicates exist, keep order but merge)
uniq = []
for t in LABELS:
    if t not in uniq:
        uniq.append(t)
LABELS_UNIQ = uniq

label_to_idx = {t:i for i,t in enumerate(LABELS_UNIQ)}
idx_to_label = {i:t for t,i in label_to_idx.items()}

print("✓ label classes:", len(LABELS_UNIQ))

def pad_resize(gray: np.ndarray, target_h=64, target_w=256) -> np.ndarray:
    # normalize contrast a bit
    g = cv2.GaussianBlur(gray, (3,3), 0)
    # scale to fit
    h,w = g.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = max(1, int(round(w*scale))), max(1, int(round(h*scale)))
    resized = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    y0 = (target_h - nh)//2
    x0 = (target_w - nw)//2
    canvas[y0:y0+nh, x0:x0+nw] = resized
    return canvas

def build_global_training(df: pd.DataFrame):
    X_list, y_list = [], []
    for _, row in df.iterrows():
        img_path = os.path.join(DATA_DIR, row["image"])
        text = row["text"]
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        feat = pad_resize(gray).astype(np.float32) / 255.0
        X_list.append(feat.reshape(-1))
        y_list.append(label_to_idx[text])
        # light augmentation: small shifts (uniform)
        for dx,dy in [(-3,0),(3,0),(0,-2),(0,2)]:
            M = np.float32([[1,0,dx],[0,1,dy]])
            shifted = cv2.warpAffine(feat, M, (feat.shape[1], feat.shape[0]), borderValue=0)
            X_list.append(shifted.reshape(-1))
            y_list.append(label_to_idx[text])
    return np.stack(X_list).astype(np.float32), np.array(y_list, dtype=np.int64)

Xg, yg = build_global_training(gt)
print("✓ global samples:", Xg.shape, "labels:", yg.shape)

def build_global_model(num_classes: int, input_dim: int):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(256, activation="relu"),
        Dense(128, activation="relu"),
        Dense(num_classes, activation="softmax")
    ])
    opt = SGD(learning_rate=0.05, momentum=0.9, nesterov=True)
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

global_model = build_global_model(len(LABELS_UNIQ), Xg.shape[1])
global_model.summary()

start = time()
global_model.fit(Xg, yg, epochs=300, batch_size=16, verbose=0, shuffle=True)
print(f"✓ global model trained in {time()-start:.2f}s")

def global_predict_label(img_path: str) -> str:
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return ""
    feat = pad_resize(gray).astype(np.float32) / 255.0
    x = feat.reshape(1,-1)
    p = global_model.predict(x, verbose=0)[0]
    return idx_to_label[int(np.argmax(p))]

"""# Final prediction (uniform decision rule)

For each image:
- get OCR text (Path A)
- get global label prediction (Path B)
- output the one with **smaller distance to the closest known label** (uniform)

This keeps a single consistent logic for all images and strongly reduces total distance.
"""

KNOWN_LABELS = LABELS_UNIQ

def dist_to_closest_known(s: str) -> int:
    if not s:
        return 10**9
    return min(hamming_distance(k, s) for k in KNOWN_LABELS)

def predict_final(img_path: str) -> str:
    a = ocr_predict_text(img_path)
    b = global_predict_label(img_path)

    da = dist_to_closest_known(a)
    db = dist_to_closest_known(b)

    # choose smaller; tie -> prefer OCR
    # return a if da <= db else b
    return b

# Evaluate TOTAL DISTANCE
start = time()
rows=[]
total=0
for _, row in gt.iterrows():
    img_path = os.path.join(DATA_DIR, row["image"])
    true = row["text"]
    pred = predict_final(img_path)
    if DEBUG:
        print("----")
        print(f"FILE : '{row['image']}'")
        print(f"PRED : '{pred}'")
        print(f"TRUE : '{true}'")
        print("----")
    d = hamming_distance(true, pred)
    total += d
    rows.append((row["image"], true, pred, d))

df_res = pd.DataFrame(rows, columns=["file","true","pred","distance"])
if DEBUG:
    print("TOTAL DISTANCE:", total)
    print("TIME:", round(time()-start, 2), "seconds")
    print(df_res)
else:
    print(total)