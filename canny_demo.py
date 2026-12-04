import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the input image
img = cv2.imread("images/odd_shape2.jpg")
blur = cv2.GaussianBlur(img, (5, 5), 0)  # Apply Gaussian blur to reduce noise

# Convert to grayscale (Canny works on grayscale images)
gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)

# Apply Canny edge detection
# Parameters: lower and upper thresholds for hysteresis
lower = 10
upper = 20
edges = cv2.Canny(gray, lower, upper)

# Display original image and edge-detected image
plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(edges, cmap='gray')
plt.title("Edge-Detected Image")
plt.axis('off')

plt.tight_layout()
plt.show()
