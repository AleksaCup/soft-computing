import os
import sys
import time
import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.optimizers import SGD

# =============================
# CONFIG
# =============================
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
CSV_PATH = os.path.join(DATA_DIR, "texts.csv")

IMG_SIZE = 28
EPOCHS = 2000
MIN_AREA = 80
DEBUG = True

# =============================
# UTILS
# =============================
def normalize_columns(df):
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    return df

def hamming_distance(a, b):
    n = min(len(a), len(b))
    dist = sum(a[i] != b[i] for i in range(n))
    return dist + abs(len(a) - len(b))

def load_image(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

def image_gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

def image_bin(image_gs):
    _, image_bin = cv2.threshold(
        image_gs, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return image_bin

def resize_region(region):
    return cv2.resize(
        region,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

def scale_to_range(image):
    return image / 255.0

def matrix_to_vector(image):
    return image.flatten()

def prepare_for_ann(regions):
    return [matrix_to_vector(scale_to_range(r)) for r in regions]

def winner(output):
    return max(enumerate(output), key=lambda x: x[1])[0]

# =============================
# ROI + DISTANCES (PRACTICE STYLE)
# =============================
def select_roi_with_distances(image_bin):
    contours, _ = cv2.findContours(
        image_bin.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    regions_array = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)

        if area > MIN_AREA:
            region = image_bin[y:y+h+1, x:x+w+1]
            regions_array.append(
                (resize_region(region), (x, y, w, h))
            )

    regions_array = sorted(regions_array, key=lambda x: x[1][0])

    regions = [r[0] for r in regions_array]
    rects = [r[1] for r in regions_array]

    distances = []
    for i in range(len(rects) - 1):
        x, y, w, h = rects[i]
        x2, _, _, _ = rects[i + 1]
        distances.append(x2 - (x + w))

    return regions, distances

# =============================
# DISPLAY RESULT WITH SPACES (3 GAP LEVELS)
# =============================
def display_result_with_spaces(outputs, alphabet, distances):
    # Ako nema dovoljno razmaka, samo spoji
    if len(distances) < 1:
        return "".join(alphabet[winner(o)] for o in outputs)

    distances = np.array(distances).reshape(-1, 1)

    # KAO U VEŽBI: 2 klastera
    k_means = KMeans(n_clusters=2, n_init=10)
    k_means.fit(distances)

    centers = k_means.cluster_centers_.flatten()
    space_cluster = np.argmax(centers)   # veći razmak = space

    # dodatni prag – OVO JE KALIBRACIJA
    mean_gap = np.mean(distances)
    std_gap = np.std(distances)

    result = alphabet[winner(outputs[0])]

    for i in range(1, len(outputs)):
        gap = distances[i - 1][0]
        label = k_means.labels_[i - 1]

        # razmak samo ako je:
        # 1) u space klasteru
        # 2) dovoljno veći od proseka
        if label == space_cluster and gap > mean_gap + 0.5 * std_gap:
            result += " "

        result += alphabet[winner(outputs[i])]

    return result

# =============================
# ANN
# =============================
def create_ann(output_size):
    ann = Sequential()
    ann.add(Input(shape=(IMG_SIZE * IMG_SIZE,)))
    ann.add(Dense(128, activation="sigmoid"))
    ann.add(Dense(output_size, activation="sigmoid"))
    return ann

def train_ann(ann, X_train, y_train):
    sgd = SGD(learning_rate=0.01, momentum=0.9)
    ann.compile(loss="mean_squared_error", optimizer=sgd)
    ann.fit(
        np.array(X_train, np.float32),
        np.array(y_train, np.float32),
        epochs=EPOCHS,
        batch_size=1,
        shuffle=False,
        verbose=0
    )
    return ann

# =============================
# OUTPUT VECTOR PER REGION
# =============================
def convert_output_for_regions(labels, alphabet):
    outputs = []
    for c in labels:
        v = np.zeros(len(alphabet))
        v[alphabet.index(c)] = 1
        outputs.append(v)
    return np.array(outputs)

# =============================
# OCR PREDICTION
# =============================
def predict_text(img, ann, alphabet):
    img_gray = image_gray(img)
    img_bin = image_bin(img_gray)

    regions, distances = select_roi_with_distances(img_bin)
    if not regions:
        return ""

    inputs = prepare_for_ann(regions)
    outputs = ann.predict(np.array(inputs, np.float32), verbose=0)

    return display_result_with_spaces(outputs, alphabet, distances)

# =============================
# MAIN
# =============================
def main():
    start = time.time()
    df = normalize_columns(pd.read_csv(CSV_PATH, sep="|"))

    images = []
    texts = []
    for _, row in df.iterrows():
        images.append(os.path.join(DATA_DIR, row["image"]))
        texts.append(row["text"])

    alphabet = sorted(set("".join(texts)))

    # TRAINING SET
    train_regions = []
    train_labels = []

    for img_path, text in zip(images, texts):
        img = load_image(img_path)
        img_bin = image_bin(image_gray(img))
        regions, _ = select_roi_with_distances(img_bin)

        for r, c in zip(regions, text.replace(" ", "")):
            train_regions.append(r)
            train_labels.append(c)

    X = prepare_for_ann(train_regions)
    y = convert_output_for_regions(train_labels, alphabet)

    ann = create_ann(len(alphabet))
    ann = train_ann(ann, X, y)

    # EVALUATION + DEBUG
    total_dist = 0

    print("\n================ OCR DEBUG =================")
    for img_path, gt in zip(images, texts):
        img = load_image(img_path)
        pred = predict_text(img, ann, alphabet)
        d = hamming_distance(gt, pred)
        total_dist += d

        if DEBUG:
            print(f"\nFILE: {os.path.basename(img_path)}")
            print(f"GT   : '{gt}'")
            print(f"PRED : '{pred}'")
            print(f"DIST : {d}")

    print("\n==========================================")
    print(f"\nTOTAL DISTANCE: {total_dist}")
    print(f"Runtime: {time.time() - start:.2f}s")

if __name__ == "__main__":
    main()
