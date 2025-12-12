import cv2
import numpy as np
def recortar_imagen_papaAB(path_entrada, path_salida):
    """
    Recorta la imagen según las coordenadas proporcionadas por el usuario.
    - Imagen original: sistema estándar (0,0) esquina superior izquierda.
    - Se asume que las coordenadas negativas en Y representan desplazamiento y
      deben tomarse como valores absolutos.
    """

    # Coordenadas proporcionadas
    # NOTA: En este caso, x2 y y2 son menores que x1 y y1, lo cual es incorrecto
    # si las quieres usar para definir el área de recorte. El recorte va de (y1:y2, x1:x2).
    # Deberías usar: (y_inicio:y_fin, x_inicio:x_fin), donde fin > inicio.
    # Supongamos que quisiste usar: x1=500, y1=720, x2=2250, y2=2350

    x1, y1 = 500, 720
    x2, y2 = 2250, 2350

    # Cargar imagen
    img = cv2.imread(path_entrada)

    if img is None:
        # Aquí también es buena práctica imprimir la ruta para el usuario
        raise ValueError(f"No se pudo cargar la imagen: '{path_entrada}'. Verifique la ruta y el nombre del archivo.")

    # Validar dimensiones
    alto, ancho = img.shape[:2]
    # También hay que validar que x1 e y1 no sean mayores que las dimensiones (aunque no son comunes en recortes)
    if x2 > ancho or y2 > alto:
        raise ValueError(f"Las coordenadas ({x2}, {y2}) exceden el tamaño de la imagen ({ancho}, {alto}).")
    
    # Asegurarse de que las coordenadas de inicio no sean mayores que las de fin
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Las coordenadas de inicio deben ser menores que las coordenadas de fin.")

    # Realizar recorte: OpenCV usa [fila:fila, columna:columna] o [Y1:Y2, X1:X2]
    # 
    recorte = img[y1:y2, x1:x2]

    # Guardar resultado
    cv2.imwrite(path_salida, recorte)

    return recorte # La función devuelve el recorte
def recortar_imagen_papaCD(path_entrada, path_salida):
    """
    Recorta la imagen según las coordenadas proporcionadas por el usuario.
    - Imagen original: sistema estándar (0,0) esquina superior izquierda.
    - Se asume que las coordenadas negativas en Y representan desplazamiento y
      deben tomarse como valores absolutos.
    """

    # Coordenadas proporcionadas
    # Las coordenadas en y se corrigen automáticamente con abs()
    x1, y1 = 72, abs(-900)
    x2, y2 = 2250, abs(-2991) 


    # Cargar imagen
    img = cv2.imread(path_entrada)

    if img is None:
        # Aquí también es buena práctica imprimir la ruta para el usuario
        raise ValueError(f"No se pudo cargar la imagen: '{path_entrada}'. Verifique la ruta y el nombre del archivo.")

    # Validar dimensiones
    alto, ancho = img.shape[:2]
    # También hay que validar que x1 e y1 no sean mayores que las dimensiones (aunque no son comunes en recortes)
    if x2 > ancho or y2 > alto:
        raise ValueError(f"Las coordenadas ({x2}, {y2}) exceden el tamaño de la imagen ({ancho}, {alto}).")
    
    # Asegurarse de que las coordenadas de inicio no sean mayores que las de fin
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Las coordenadas de inicio deben ser menores que las coordenadas de fin.")

    # Realizar recorte: OpenCV usa [fila:fila, columna:columna] o [Y1:Y2, X1:X2]
    # 
    recorte = img[y1:y2, x1:x2]

    # Guardar resultado
    cv2.imwrite(path_salida, recorte)

    return recorte # La función devuelve el recorte
def reducir_escala_potato(img, factor=0.4):
    """
    Reduce la escala de una imagen al 75% de su tamaño original.
    """
    nuevo_ancho = int(img.shape[1] * factor)
    nuevo_alto = int(img.shape[0] * factor)
    nueva_img = cv2.resize(img, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_AREA)
    return nueva_img