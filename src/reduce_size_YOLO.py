import cv2
import os
import argparse


def resize_image(input_path, output_path, max_size=(640, 640)):
    """Resize an image to fit within max_size while keeping aspect ratio.

    Args:
        input_path: Path to the input image
        output_path: Path to save the resized image
        max_size: Maximum (width, height) as a tuple
    """
    image = cv2.imread(input_path)

    if image is None:
        print(f"Aviso: no se pudo leer la imagen {input_path}")
        return False

    h, w = image.shape[:2]
    max_w, max_h = max_size
    scale = min(max_w / w, max_h / h, 1.0)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    if (new_w, new_h) == (w, h):
        resized = image
    else:
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    success = cv2.imwrite(output_path, resized)
    if success:
        print(f"Guardada: {output_path} ({new_w}x{new_h})")
    else:
        print(f"Error al guardar: {output_path}")
    return success


def process_folder(input_dir='probando', output_dir='images_n', max_size=(640, 640)):
    if not os.path.isdir(input_dir):
        print(f"Error: el directorio de entrada '{input_dir}' no existe")
        return 0

    os.makedirs(output_dir, exist_ok=True)

    valid_ext = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    processed = 0

    for entry in os.listdir(input_dir):
        in_path = os.path.join(input_dir, entry)
        if not os.path.isfile(in_path):
            continue

        _, ext = os.path.splitext(entry)
        if ext.lower() not in valid_ext:
            print(f"Omitido (extensión): {entry}")
            continue

        out_path = os.path.join(output_dir, entry)
        if resize_image(in_path, out_path, max_size=max_size):
            processed += 1

    print(f"Procesadas {processed} imágenes. Salida en '{output_dir}'")
    return processed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Redimensionar imágenes de `probando` a `images_n` manteniendo nombres')
    parser.add_argument('--input', '-i', default='probando', help='Carpeta de imágenes de entrada')
    parser.add_argument('--output', '-o', default='images_n', help='Carpeta de salida')
    parser.add_argument('--width', '-W', type=int, default=640, help='Ancho máximo')
    parser.add_argument('--height', '-H', type=int, default=640, help='Alto máximo')
    args = parser.parse_args()

    process_folder(input_dir=args.input, output_dir=args.output, max_size=(args.width, args.height))