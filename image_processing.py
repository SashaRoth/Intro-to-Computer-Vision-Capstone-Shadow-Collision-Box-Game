# Our custom image processing functions, which replace certain OpenCV functions
# These are mostly copied/modified from our in-class assignments A1-7

import cv2
import numpy as np
import image_manipulation as im

def otsu_threshold(img):
    """Global OTSU threshold, implementation taken from class assignments"""
    #  1. normalised histogram p over 256 levels      (np.bincount, minlength=256)
    hist = np.bincount(img.flat, minlength=256)
    norm = hist / np.sum(hist)
    levels = np.linspace(0, 255, 256)
    #  2. w0 = cumsum(p);  mu = cumsum(p * levels);  mu_T = mu[-1]
    w0 = np.cumsum(norm)
    mu = np.cumsum(norm * levels)
    mu_T = mu[-1]
    #  3. sigma_B^2 for every t at once, with empty classes set to 0
    with np.errstate(divide='ignore', invalid='ignore'): #added this because it kept yelling at me
        sigma2 = np.where((w0 > 0) & (w0 < 1), np.power((mu_T * w0) - mu, 2) / (w0 * (1 - w0)), 0.0)
    #  4. return int(argmax)
    return int(np.argmax(sigma2))

def keep_largest_contour(mask):
    """Keeps only the largest contour in a binary mask"""
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    #get the sizes of the contours
    contour_sizes = [cv2.contourArea(contour) for contour in contours]
    cont = max(contours, key=cv2.contourArea)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, [cont], -1, 255, cv2.FILLED)
    return np.bitwise_and(mask, out)

def hole_removal(mask):
    """Removes holes from a binary mask using contours"""
    flipped = 255 - mask.astype(np.uint8)  # Invert the mask to get holes as foreground
    removed = keep_largest_contour(flipped)  # Keep only the largest hole (the background)
    cleaned = 255 - removed.astype(np.uint8)  # Invert back to original mask
    return cleaned.astype(np.bool)