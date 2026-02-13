import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

def main():
    data_folder = sys.argv[1]
    img_path = os.path.join(data_folder, "bloodcells.jpg")
    img = cv2.imread(img_path)
    if img is None:
        print("Slika nije pronadjena.")
        return

    #to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    #to redude noise
    blur = cv2.GaussianBlur(gray, (9, 9), 0)

    #adaptive thresholding za izdvajanje celija
    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        5
    )

    # Morfoloska operacija da se spoje unutrasnje rupe u eritrocitima
    kernel = np.ones((3, 3), np.uint8)
    closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Dalje malo otvaranje da se odvoje spojene celije
    opening = cv2.morphologyEx(closing, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    areas = [cv2.contourArea(c) for c in contours]
    # areas_sorted = sorted(areas)
    # print(areas_sorted[:40])
    # print(areas_sorted[-20:])
    # plt.hist(areas, bins=50)
    # plt.show()

    #filtriranje kontura
    # debug = img.copy()
    rbc_count = 0
    for c in contours:
        area = cv2.contourArea(c)
        if 200 < area < 15000:  # biram empirijski na osnobu histograma
            rbc_count += 1
            # cv2.drawContours(debug, [c], -1, (0, 255, 0), 1)

    # cv2.imwrite("debug_contours.png", debug)
    print(rbc_count)


if __name__ == "__main__":
    main()
