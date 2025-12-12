# main_processor.py
#lbrerias
import cv2
import os
from pathlib import Path
# Importamos las funciones específicas de cada módulo
from resizer_potato import recortar_imagen_papaAB, recortar_imagen_papaCD, reducir_escala_potato
from resizer_olluco import recortar_imagen_OLLUCOAB, recortar_imagen_OLLUCOCD, reducir_escala_olluco
from segment_potato import segmentar_papa
from segment_olluco import segmentar_olluco
import os

def procesar_imagenes_ollucos(carpeta_entrada, carpeta_salida):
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
                mask, masked = segmentar_olluco(img_final)
                cv2.imwrite(path_salida, masked)
                print(f"✓ Procesado (AB): {archivo}")
                procesados += 1
                
            elif ultimo_char in ['c', 'd']:
                # Recorte CD
                img_recortada = recortar_imagen_OLLUCOCD(path_entrada, path_salida)
                # Reducir escala
                img_final = reducir_escala_olluco(img_recortada)
                # Guardar imagen final
                mask, masked = segmentar_olluco(img_final)
                cv2.imwrite(path_salida, masked)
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
                img_recortada = recortar_imagen_papaAB(path_entrada, path_salida)
                # Reducir escala
                img_final = reducir_escala_potato(img_recortada)
                # Guardar imagen final
                mask, masked = segmentar_papa(img_final)
                cv2.imwrite(path_salida, masked)
                print(f"✓ Procesado (AB): {archivo}")
                procesados += 1
                
            elif ultimo_char in ['c', 'd']:
                # Recorte CD
                img_recortada = recortar_imagen_papaCD(path_entrada, path_salida)
                # Reducir escala
                img_final = reducir_escala_potato(img_recortada)
                # Guardar imagen final
                mask, masked = segmentar_papa(img_final)
                cv2.imwrite(path_salida, masked)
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
    carpeta_entrada_olluco = "olluco/SANOS"
    carpeta_salida_olluco = "olluco/SANOS_segementados"  # Cambia esta ruta según necesites
    carpeta_entrada_papa = "papa/Sanas"
    carpeta_salida_papa = "papa/Sanas_segmentadas"  # Cambia
    procesar_imagenes_ollucos(carpeta_entrada_olluco, carpeta_salida_olluco)
    procesar_imagenes_papas(carpeta_entrada_papa, carpeta_salida_papa)