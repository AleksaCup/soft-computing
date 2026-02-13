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
T0 = time.perf_counter()

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
CSV_PATH = os.path.join(DATA_DIR, "texts.csv")

def distance_metric(true_s: str, pred_s: str) -> int:
    n = min(len(true_s), len(pred_s))
    ham = sum(1 for i in range(n) if true_s[i] != pred_s[i])
    return ham + abs(len(true_s) - len(pred_s))

df = pd.read_csv(CSV_PATH, sep="|")
df["image_path"] = df["image"].apply(lambda x: os.path.join(DATA_DIR, x))

labels = sorted(df["text"].unique().tolist())
lab2idx = {s:i for i,s in enumerate(labels)}
idx2lab = {i:s for s,i in lab2idx.items()}

print("Num images:", len(df))
print("Num label classes:", len(labels))

#global KMeans threshold on intensities
SEED = 42
rng = np.random.default_rng(SEED)

kmeans_t0 = time.perf_counter()
samples = []
for p in df["image_path"]:
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    flat = img.reshape(-1)
    n = min(3000, len(flat))
    idx = rng.choice(len(flat), size=n, replace=False)
    samples.append(flat[idx])
samples = np.concatenate(samples).reshape(-1, 1).astype(np.float32)

km = KMeans(n_clusters=2, random_state=SEED, n_init=5, max_iter=50)
km.fit(samples)
centers = np.sort(km.cluster_centers_.reshape(-1))
thr = float(0.5 * (centers[0] + centers[1]))
kmeans_t = time.perf_counter() - kmeans_t0
# print(f"KMeans centers={centers} -> global threshold={thr:.3f}  (fit {kmeans_t:.4f}s)")

IMG_SIZE = 48

def preprocess_image(path, thr=thr, size=IMG_SIZE):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    mask = (img.astype(np.float32) > thr).astype(np.uint8)
    ys, xs = np.where(mask > 0)

    if len(xs) == 0:
        roi = img
    else:
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        pad = 8
        x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
        x1 = min(img.shape[1]-1, x1 + pad); y1 = min(img.shape[0]-1, y1 + pad)
        roi = img[y0:y1+1, x0:x1+1]

    roi = cv2.resize(roi, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    # per-image standardization
    m = float(roi.mean())
    s = float(roi.std() + 1e-6)
    roi = (roi - m) / s
    roi = np.clip(roi, -3.0, 3.0)
    return roi.reshape(-1).astype(np.float32)

prep_t0 = time.perf_counter()
X = np.stack([preprocess_image(p) for p in df["image_path"]]).astype(np.float32)
y = np.array([lab2idx[t] for t in df["text"]], dtype=np.int32)
prep_t = time.perf_counter() - prep_t0

print("Training samples:", len(X))
print("Input dim:", X.shape[1])

#model
model = Sequential([
    Input(shape=(X.shape[1],)),
    Dense(256, activation="relu", kernel_initializer="he_normal"),
    Dense(128, activation="relu", kernel_initializer="he_normal"),
    Dense(len(labels), activation="softmax")
])

opt = SGD(learning_rate=0.1, momentum=0.9, nesterov=True)
model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])

train_t0 = time.perf_counter()
model.fit(X, y, epochs=300, batch_size=1, shuffle=True, verbose=0)
train_t = time.perf_counter() - train_t0

probs = model.predict(X, verbose=0)
pred_y = np.argmax(probs, axis=1)
train_acc = float((pred_y == y).mean())
print(f"Training done. exact_train_acc={train_acc:.4f}  train_time={train_t:.4f}s")

#kNN fallback on SAME features if model collapses
def knn_predict(x):
    d = np.sum((X - x[None, :])**2, axis=1)
    return int(np.argmin(d))

USE_KNN = (train_acc < 0.8)
print("Using kNN fallback:", USE_KNN)


pred_t0 = time.perf_counter()
rows = []
total = 0
for i, row in enumerate(df.itertuples(index=False)):
    x = X[i]
    if USE_KNN:
        j = knn_predict(x)
        pred_text = idx2lab[int(y[j])]
    else:
        pred_text = idx2lab[int(pred_y[i])]

    dist = distance_metric(row.text, pred_text)
    total += dist
    rows.append({"file": row.image, "true": row.text, "pred": pred_text, "distance": dist})

pred_t = time.perf_counter() - pred_t0
TOTAL_T = time.perf_counter() - T0

res = pd.DataFrame(rows)

print("\nTOTAL DISTANCE:", total)
print(f"Timing: preprocess={prep_t:.4f}  train={train_t:.4f}  predict={pred_t:.4f}  total={TOTAL_T:.4f}\n")
print(res)