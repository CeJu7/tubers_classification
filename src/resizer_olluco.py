import cv2
import os
from pathlib import Path

def recortar_imagen_OLLUCOAB(path_entrada, path_salida):
    """
    Recorta la imagen según las coordenadas proporcionadas por el usuario.
    - Imagen original: sistema estándar (0,0) esquina superior izquierda.
    - Se asume que las coordenadas negativas en Y representan desplazamiento y
      deben tomarse como valores absolutos.
    """

    x1, y1 = 600, 420
    x2, y2 = 1900, 2350

    # Cargar imagen
    img = cv2.imread(path_entrada)

    if img is None:
        raise ValueError(f"No se pudo cargar la imagen: '{path_entrada}'. Verifique la ruta y el nombre del archivo.")

    # Validar dimensiones
    alto, ancho = img.shape[:2]
    if x2 > ancho or y2 > alto:
        raise ValueError(f"Las coordenadas ({x2}, {y2}) exceden el tamaño de la imagen ({ancho}, {alto}).")
    
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Las coordenadas de inicio deben ser menores que las coordenadas de fin.")

    # Realizar recorte
    recorte = img[y1:y2, x1:x2]

    # Guardar resultado
    cv2.imwrite(path_salida, recorte)

    return recorte

def recortar_imagen_OLLUCOCD(path_entrada, path_salida):
    """
    Recorta la imagen según las coordenadas proporcionadas por el usuario.
    - Imagen original: sistema estándar (0,0) esquina superior izquierda.
    - Se asume que las coordenadas negativas en Y representan desplazamiento y
      deben tomarse como valores absolutos.
    """

    x1, y1 = 200, 520
    x2, y2 = 2700, 2600

    # Cargar imagen
    img = cv2.imread(path_entrada)

    if img is None:
        raise ValueError(f"No se pudo cargar la imagen: '{path_entrada}'. Verifique la ruta y el nombre del archivo.")

    # Validar dimensiones
    alto, ancho = img.shape[:2]
    if x2 > ancho or y2 > alto:
        raise ValueError(f"Las coordenadas ({x2}, {y2}) exceden el tamaño de la imagen ({ancho}, {alto}).")
    
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Las coordenadas de inicio deben ser menores que las coordenadas de fin.")

    # Realizar recorte
    recorte = img[y1:y2, x1:x2]

    # Guardar resultado
    cv2.imwrite(path_salida, recorte)

    return recorte

def reducir_escala_olluco(img, factor=0.35):
    """
    Reduce la escala de una imagen al 35% de su tamaño original.
    """
    nuevo_ancho = int(img.shape[1] * factor)
    nuevo_alto = int(img.shape[0] * factor)
    nueva_img = cv2.resize(img, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_AREA)
    return nueva_img

def procesar_imagenes_papas(carpeta_entrada, carpeta_salida):
    """
    Procesa todas las imágenes en la carpeta de entrada:
    - Imágenes terminadas en 'a' o 'b': recorte AB + reducción de escala
    - Imágenes terminadas en 'c' o 'd': recorte CD + reducción de escala
    """
    
    # Crear carpeta de salida si no existe
    Path(carpeta_salida).mkdir(parents=True, exist_ok=True)
    
    # Obtener lista de archivos .jpg en la carpeta
    archivos = sorted([f for f in os.listdir(carpeta_entrada) if f.lower().endswith('.jpg')])
    
    procesados = 0
    errores = 0
    
    for archivo in archivos:
        try:
            # Obtener el nombre sin extensión
            nombre_sin_ext = os.path.splitext(archivo)[0]
            
            # Verificar el último caracter antes de la extensión
            ultimo_char = nombre_sin_ext[-1].lower()
            
            path_entrada = os.path.join(carpeta_entrada, archivo)
            path_salida = os.path.join(carpeta_salida, archivo)
            
            # Procesar según el último caracter
            if ultimo_char in ['a', 'b']:
                # Recorte AB
                img_recortada = recortar_imagen_OLLUCOAB(path_entrada, path_salida)
                # Reducir escala
                img_final = reducir_escala_olluco(img_recortada)
                # Guardar imagen final
                cv2.imwrite(path_salida, img_final)
                print(f"✓ Procesado (AB): {archivo}")
                procesados += 1
                
            elif ultimo_char in ['c', 'd']:
                # Recorte CD
                img_recortada = recortar_imagen_OLLUCOCD(path_entrada, path_salida)
                # Reducir escala
                img_final = reducir_escala_olluco(img_recortada)
                # Guardar imagen final
                cv2.imwrite(path_salida, img_final)
                print(f"✓ Procesado (CD): {archivo}")
                procesados += 1
                
            else:
                print(f"⊗ Omitido (no termina en a/b/c/d): {archivo}")
                
        except Exception as e:
            print(f"✗ Error procesando {archivo}: {str(e)}")
            errores += 1
    
    print(f"\n{'='*50}")
    print(f"Resumen:")
    print(f"  - Imágenes procesadas: {procesados}")
    print(f"  - Errores: {errores}")
    print(f"  - Total archivos: {len(archivos)}")
    print(f"{'='*50}")

# Uso del script
if __name__ == "__main__":
    carpeta_entrada = "olluco/SANOS"
    carpeta_salida = "olluco/SANOS_procesadas"  # Cambia esta ruta según necesites
    
    procesar_imagenes_papas(carpeta_entrada, carpeta_salida)