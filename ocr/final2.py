import os
import sys
import time
import numpy as np
import pandas as pd
import cv2
from sklearn.cluster import KMeans

from keras.models import Sequential
from keras.layers import Dense, Input
from keras.optimizers import SGD

DEBUG = False

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
CSV_PATH = os.path.join(DATA_DIR, "texts.csv")

def distance_metric(true_s: str, pred_s: str) -> int:
    n = min(len(true_s), len(pred_s))
    ham = sum(1 for i in range(n) if true_s[i] != pred_s[i])
    return ham + abs(len(true_s) - len(pred_s))

df = pd.read_csv(CSV_PATH, sep="|")
df["image_path"] = df["image"].apply(lambda x: os.path.join(DATA_DIR, x))

labels = sorted(df["text"].unique().tolist())
lab2idx = {s: i for i, s in enumerate(labels)}
idx2lab = {i: s for s, i in lab2idx.items()}
print(lab2idx)
print(idx2lab)

#global KMeans threshold
SEED = 42
rng = np.random.default_rng(SEED)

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
km = KMeans(n_clusters=2, random_state=SEED, n_init=5, max_iter=50)
km.fit(samples)
centers = np.sort(km.cluster_centers_.reshape(-1))
thr = float(0.5 * (centers[0] + centers[1]))

IMG_SIZE = 48

def preprocess_image(path, thr=thr, size=IMG_SIZE):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")

    mask = (img.astype(np.float32) > thr).astype(np.uint8)
    ys, xs = np.where(mask > 0)

    if len(xs) == 0:
        roi = img
    else:
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        pad = 8
        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(img.shape[1] - 1, x1 + pad)
        y1 = min(img.shape[0] - 1, y1 + pad)
        roi = img[y0:y1 + 1, x0:x1 + 1]

    roi = cv2.resize(roi, (size, size), interpolation=cv2.INTER_AREA)
    roi = (roi.astype(np.float32) > thr).astype(np.float32)
    return roi.reshape(-1).astype(np.float32)

X = np.stack([preprocess_image(p) for p in df["image_path"]]).astype(np.float32)
y = np.array([lab2idx[t] for t in df["text"]], dtype=np.int32)
Y = np.eye(len(labels), dtype=np.float32)[y]

model = Sequential([
    Input(shape=(X.shape[1],)),
    Dense(256, activation="sigmoid"),
    Dense(len(labels), activation="sigmoid")
])

opt = SGD(learning_rate=0.01, momentum=0.9)
model.compile(optimizer=opt, loss="mean_squared_error")
model.fit(X, Y, epochs=3000, batch_size=1, shuffle=False, verbose=0)

probs = model.predict(X, verbose=0)
pred_y = np.argmax(probs, axis=1)

total = 0
for i, row in enumerate(df.itertuples(index=False)):
    pred_text = idx2lab[int(pred_y[i])]
    dist = distance_metric(row.text, pred_text)
    total += dist

    if DEBUG:
        print("----------------------------------------")
        print(f"{row.image}")
        print(f"GT:       {row.text!r}")
        print(f"PRED:     {pred_text!r}")
        print(f"Distance: {dist}")
        print("----------------------------------------")

if not DEBUG:
    print(total)
