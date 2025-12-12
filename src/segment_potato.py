import cv2
import numpy as np
from skimage.filters import threshold_otsu
def segmentar_papa(img):

    if len(img.shape) == 3:
        img_color = img.copy()
    else:
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # Convertir a HSV
    hsv = cv2.cvtColor(img_color, cv2.COLOR_BGR2HSV)
    
    # Usar canal de Saturación y Valor
    s_channel = hsv[:,:,1]
    v_channel = hsv[:,:,2]

    # ======================================================
    # MÉTODO 2: ELIMINACIÓN DE SOMBRAS (BLACK-HAT)
    # ======================================================
    # Kernel grande para capturar sombras extendidas
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51,51))
    
    # Black-hat: resalta las zonas oscuras (sombras)
    blackhat = cv2.morphologyEx(v_channel, cv2.MORPH_BLACKHAT, kernel)
    
    # Quitar sombras sumando lo que detectó el blackhat
    v_no_shadow = cv2.add(v_channel, blackhat)

    # ======================================================
    # Nueva combinación usando el V corregido
    # ======================================================
    combined = cv2.addWeighted(s_channel, 0.7, v_no_shadow, 0.3, 0)

    # Parámetros
    smooth_size = 13
    close_size = 80
    open_size = 7
    
    # Suavizado
    sigma = smooth_size / 5
    img_blur = cv2.GaussianBlur(combined, (0,0), sigmaX=sigma)
    
    # Otsu
    level = threshold_otsu(img_blur)
    thresh_img = (img_blur > level).astype(np.uint8)
    
    # Morfología
    se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    closed_mask = cv2.morphologyEx(thresh_img, cv2.MORPH_CLOSE, se_close)
    
    se_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
    opened_mask = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, se_open)
    
    # Limpiar ruido restante por componentes
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        opened_mask, connectivity=8
    )
    
    sizes = stats[1:, cv2.CC_STAT_AREA]  # Excluir fondo
    if len(sizes) > 0:
        max_label = 1 + np.argmax(sizes)
        final_mask = (labels == max_label).astype(np.uint8)
    else:
        final_mask = opened_mask
    
    # Aplicar máscara a la imagen original
    masked_color = img_color.copy()
    masked_color[final_mask == 0] = 0
    
    return final_mask.astype(np.uint8) * 255, masked_color