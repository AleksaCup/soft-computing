import os
import sys
import numpy as np
import cv2
import matplotlib
from matplotlib import pyplot as plt
import pandas as pd

matplotlib.rcParams['figure.figsize'] = 16, 12

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
CSV_PATH = os.path.join(DATA_DIR, "coin_value_count.csv")
COIN_VALUES = {"gold": 1, "red": 2, "star": 5}
BIG_AREA_THRESHOLD = 8000
VISUALIZE = False


def load_image(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def display_image(image, color, title):
    if not VISUALIZE:
        return
    if title != None:
        plt.title(title)
    if color:
        plt.imshow(image)
    else:
        plt.imshow(image, 'gray')
    # plt.axis('off')
    plt.show()



def inspect_hsv(rgb, x1, y1, x2, y2):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    roi = hsv[y1:y2, x1:x2]

    H = roi[:, :, 0]
    S = roi[:, :, 1]
    V = roi[:, :, 2]
    print("H min/max:", H.min(), H.max())
    print("S min/max:", S.min(), S.max())
    print("V min/max:", V.min(), V.max())


#binarna maska na osnovu boje
def coin_image_bin(image_rgb):
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    # ZLATNI BOJE
    # lower_gold = np.array([20, 120, 120], np.uint8)
    # upper_gold = np.array([38, 255, 255], np.uint8)
    lower_gold = np.array([18, 90, 80], np.uint8)
    upper_gold = np.array([40, 255, 255], np.uint8)
    mask_gold = cv2.inRange(hsv, lower_gold, upper_gold)

    # CRVENI BOJE
    # lower_red1 = np.array([0, 140, 140], np.uint8)
    # upper_red1 = np.array([10, 255, 255], np.uint8)
    # lower_red2 = np.array([170, 140, 140], np.uint8)
    # upper_red2 = np.array([180, 255, 255], np.uint8)

    lower_red1 = np.array([0,   110, 70], np.uint8)
    upper_red1 = np.array([10,  255, 255], np.uint8)
    lower_red2 = np.array([170, 110, 70], np.uint8)
    upper_red2 = np.array([180, 255, 255], np.uint8)

    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)

    mask = cv2.bitwise_or(mask_gold, mask_red)

    #morfoloske operacije za sum
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2) #erozija pa dilatacija
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2) #dilatacija pa erozija

    # filter za ogromne regione
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    for i in range(1, num_labels):   # 0 je pozadina
        area = stats[i, cv2.CC_STAT_AREA]
        if area > BIG_AREA_THRESHOLD:
            mask[labels == i] = 0

    return mask

#binarni image -> opening -> sure_bg -> distanceTransform -> sure_fg -> unknown -> markers
def preprocess(image_rgb, dist_factor=0.5):

    #binarna slika od boje
    img_bin = coin_image_bin(image_rgb)
    display_image(img_bin, color=False, title="Binarna maska po boji (coins)")

    #opening za dodatno ciscenje
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(img_bin, cv2.MORPH_OPEN, kernel, iterations=2)
    display_image(opening, color=False, title="Opening (ciscenje suma)")

    #dilatacija sgurna pozadina
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    display_image(sure_bg, color=False, title="Sigurna pozadina (sure_bg)")

    #distance transform
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    display_image(dist_transform, color=False, title="Distance transform")

    #safe foreground – dist_factor * max
    _, sure_fg = cv2.threshold(dist_transform, dist_factor * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    display_image(sure_fg, color=False, title=f"Safe foreground (factor={dist_factor})")

    #unknown = bg - fg
    unknown = cv2.subtract(sure_bg, sure_fg)
    display_image(unknown, color=False, title="Unknown (bg - fg)")

    #connectedComponents -> markers
    ret, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    display_image(markers, color=False, title="Markeri pre watershed")

    return {
        "bin": img_bin,
        "opening": opening,
        "sure_bg": sure_bg,
        "dist": dist_transform,
        "sure_fg": sure_fg,
        "unknown": unknown,
        "markers": markers
    }

def watershed(img_name, data_dir, dist_factor, circ_min, star_area_factor):
    img_path = os.path.join(data_dir, img_name)
    rgb = load_image(img_path)

    #zlatni coin
    # inspect_hsv_roi(rgb, 620, 260, 650, 290, "coin")

    #pesak dole
    # inspect_hsv_roi(rgb, 500, 540, 620, 600, "pesak")

    display_image(rgb, color=True, title=f"Originalna slika {img_name}")

    prep = preprocess(rgb, dist_factor)
    markers = prep["markers"]

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ws_markers = cv2.watershed(bgr.copy(), markers)
    # print(ws_markers.max(), ws_markers.min())

    # borders = (ws_markers == -1).astype(np.uint8) * 255
    # display_image(borders, color=False, title="Watershed granice")

    # overlay = rgb.copy()
    # overlay[ws_markers == -1] = [255, 0, 0]
    # display_image(overlay, color=True, title="Overlay granica na original")

    h_img, w_img = prep["bin"].shape[:2]
    labels = np.unique(ws_markers)
    #izbacuje se -1 0 1
    labels = labels[labels > 1]

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    regions = []

    for l in labels:
        region_mask = np.zeros((h_img, w_img), dtype=np.uint8)
        region_mask[ws_markers == l] = 255

        area_mask = cv2.countNonZero(region_mask)
        if area_mask < 60 or area_mask > 20000:
            continue

        ys, xs = np.where(region_mask == 255)
        x, y = xs.min(), ys.min()
        w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1

        margin = 2
        if x <= margin or y <= margin or x + w >= w_img - margin or y + h >= h_img - margin:
            continue

        # kontura -> area & circularity
        contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        perim = cv2.arcLength(contour, True) #true znaci zatvorena kontura
        if perim == 0:
            continue
        #formula za kruznost konture
        circularity = 4.0 * np.pi * area / (perim * perim)

        # HSV srednje vrednosti u regionu
        h_vals = hsv[:, :, 0][region_mask == 255]
        s_vals = hsv[:, :, 1][region_mask == 255]
        v_vals = hsv[:, :, 2][region_mask == 255]

        regions.append({
            "label": l,
            "area": area,
            "circularity": circularity,
            "bbox": (x, y, w, h),
            "h": float(np.mean(h_vals)),
            "s": float(np.mean(s_vals)),
            "v": float(np.mean(v_vals))
        })

    # #histogram za circularity
    # if VISUALIZE and regions:
    #     circs = [r["circularity"] for r in regions]
    #     plt.figure()
    #     plt.title("Histogram za circularity")
    #     plt.hist(circs, bins=15, edgecolor="black")
    #     plt.xlabel("circularity")
    #     plt.ylabel("count")
    #     plt.grid(alpha=0.3)
    #     plt.show()

    #tipicna povrsina coina
    if regions:
        typical_area = float(np.median([r["area"] for r in regions]))
    else:
        typical_area = 0.0
    star_threshold = star_area_factor * typical_area

    total_value = 0
    gold_cnt = 0
    red_cnt = 0
    star_cnt = 0

    vis_img = rgb.copy()

    for r in regions:
        if r["circularity"] < circ_min:
            continue
        
        #koristim za vizualizaciju prepoznatih coina
        # x, y, w, h = r["bbox"]
        h_mean, s_mean, v_mean = r["h"], r["s"], r["v"]

        is_red = ((h_mean < 15 or h_mean > 165) and s_mean > 100 and v_mean > 80)
        # is_yellow = (20 <= h_mean <= 38 and s_mean > 80 and v_mean > 80)
        is_yellow = (18 <= h_mean <= 40 and s_mean > 60 and v_mean > 60)

        if not (is_red or is_yellow):
            continue

        if is_red:
            val = COIN_VALUES["red"]
            red_cnt += 1
            # color = (255, 0, 0)
        else:
            if typical_area > 0 and r["area"] >= star_threshold:
                val = COIN_VALUES["star"]
                star_cnt += 1
                # color = (0, 255, 255)
            else:
                val = COIN_VALUES["gold"]
                gold_cnt += 1
                # color = (255, 215, 0)

        total_value += val
        # cv2.rectangle(vis_img, (x, y), (x + w, y + h), color, 2)
        # cv2.putText(vis_img, str(val), (x + 3, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    display_image(vis_img, color=True, title=(f"GOLD={gold_cnt}, RED={red_cnt}, STAR={star_cnt}, TOTAL={total_value}"))

    # print(f"{img_name} -> GOLD={gold_cnt}, RED={red_cnt}, STAR={star_cnt}, TOTAL={total_value}")

    return {
        "gold": gold_cnt,
        "red": red_cnt,
        "star": star_cnt,
        "total_value": total_value
    }

# claude koriscen za generisanje ispisa
def evaluate_dataset(dist_factor, circ_min, star_area_factor):
    df = pd.read_csv(CSV_PATH)

    all_preds = []
    all_truths = []
    all_errors = []

    for idx, row in df.iterrows():
        img_name = row["image_name"]
        truth = int(row["coins_value"])

        # print("\n=========================")
        # print(f"Obrada slike: {img_name}")
        # print("=========================")

        res = watershed(img_name, DATA_DIR, dist_factor, circ_min, star_area_factor)


        #RACUNAM RAZLIKU
        pred = int(res["total_value"])
        err = abs(pred - truth)

        # print(f"dobijeno= {pred}, tacno= {truth}, greska= {err}")

        all_preds.append(pred)
        all_truths.append(truth)
        all_errors.append(err)

    # print("\n================================ REZIME =================================")
    # for i, row in df.iterrows():
    #     img_name = row["image_name"]
    #     truth = all_truths[i]
    #     pred = all_preds[i]
    #     err = all_errors[i]
    #     print(f"{img_name:12s}  pred={pred:3d}, truth={truth:3d}, err={err:3d}")
    # print("=========================================================================")

    mae = np.mean(np.abs(np.array(all_preds) - np.array(all_truths)))
    return mae

if __name__ == "__main__":
    # res = watershed("image_2.jpg", DATA_DIR, dist_factor=0.5, circ_min=0.75, star_area_factor=2.5)
    # print(res)
    mae = evaluate_dataset(dist_factor=0.5, circ_min=0.75, star_area_factor=2.5)
    print(mae)
