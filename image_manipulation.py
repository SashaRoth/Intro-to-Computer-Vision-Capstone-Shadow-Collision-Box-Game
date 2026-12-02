# Module to display/print results of the pipeline.py processing steps, for debugging and visualization purposes.

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

def get(filename, extension=None):
    supported_extensions = (".png", ".jpg", ".jpeg")
    if extension and extension.lower() not in supported_extensions:
        raise ValueError(f"Unsupported image extension: {extension}")
    extensions = (extension,) if extension else supported_extensions
    image_path = next(
        (os.path.join("images", filename + ext) for ext in extensions
        if os.path.isfile(os.path.join("images", filename + ext))),
        None,
    )
    if image_path is None:
        raise FileNotFoundError(f"No matching image found for {filename!r} in 'images'.")

    with Image.open(image_path) as source_image:
        source_image = ImageOps.exif_transpose(source_image)
        image_rgb = np.asarray(source_image.convert("RGB"))
    img = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    if img is None:
        raise ValueError(f"OpenCV could not read image: {image_path}")

    return img, image_path

def display(imgs, titles):

    num = len(imgs)
    rows = 2
    cols = num//rows + (num % rows > 0)

    plt.figure(figsize=(2*num, 6))

    for i in range(num):
        plt.subplot(rows, cols, i+1)
        plt.imshow(imgs[i], cmap='gray')
        plt.axis('off')
        plt.title(titles[i])

    plt.tight_layout()
    plt.show()