import cv2
import numpy as np
from skimage.filters import threshold_otsu
def segmentar_olluco(img):
    # --- Parámetros ajustables ---
    smooth_size = 13
    close_size  = 71
    open_size   = 7
    
    # Refinamientos
    blur_before_otsu = 5
    sat_threshold = 10
    dilate_final = 1
    
    # NUEVO: Umbrales del canal V (brillo)
    v_min = 40   # elimina fondo oscuro
    v_max = 255  # mantiene el tubérculo

    # Asegurar imagen color
    if len(img.shape) == 2:
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img_color = img.copy()

    # Convertir a HSV
    hsv = cv2.cvtColor(img_color, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # --- 1) MEJORADO: Detección de fondo azul + saturación ---
    blue_mask = cv2.inRange(h, 85, 140)

    sat_mask = cv2.inRange(s, 0, sat_threshold)

    not_blue = cv2.bitwise_not(blue_mask)
    not_blue = cv2.bitwise_and(not_blue, cv2.bitwise_not(sat_mask))

    # --- 1.1 NUEVO: Filtro por brillo (canal V) ---
    value_mask = cv2.inRange(v, v_min, v_max)

    # Combinar todo: (NO azul) AND (saturado) AND (brillante)
    combined_mask = cv2.bitwise_and(not_blue, value_mask)

    # --- 2) Suavizado doble ---
    smoothed = cv2.GaussianBlur(combined_mask, (smooth_size, smooth_size), 0)
    smoothed = cv2.medianBlur(smoothed, blur_before_otsu)

    # --- 3) Otsu ---
    _, otsu = cv2.threshold(smoothed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # --- 4) Morfología optimizada ---
    se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    closed = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, se_close)

    se_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, se_open)

    se_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_final, dilate_final))
    opened = cv2.dilate(opened, se_dilate, iterations=1)

    # --- 5) Selección del componente principal ---
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)

    if num_labels > 1:
        total_area = img_color.shape[0] * img_color.shape[1]
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_components = areas > (total_area * 0.01)

        if np.any(valid_components):
            valid_areas = areas[valid_components]
            valid_labels = np.where(valid_components)[0] + 1
            max_label = valid_labels[np.argmax(valid_areas)]
            final_mask = (labels == max_label).astype(np.uint8) * 255
        else:
            final_mask = opened
    else:
        final_mask = opened

    # --- 6) Suavizado final del contorno ---
    se_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, se_smooth)

    # Aplicar máscara
    result = img_color.copy()
    result[final_mask == 0] = 0

    return final_mask, result

