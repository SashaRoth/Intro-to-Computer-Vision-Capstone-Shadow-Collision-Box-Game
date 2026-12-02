# standard imports
import os
import sys
import csv
import cv2
import numpy as np
import subprocess

# custom imports
import cvat
import image_processing as ip
import image_manipulation as im
import evaluation as eval

# parameters
image_argument = sys.argv[1] if len(sys.argv) > 1 else "testshadow"
sigma = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
shift = float(sys.argv[3]) if len(sys.argv) > 3 else 45
blur_size = (int(sigma*6+1), int(sigma*6+1))

filename, extension = os.path.splitext(os.path.basename(image_argument))
img, image_path = im.get(image_argument)
benchmark = cvat.load_image(filename)

if benchmark is None:
    print("No benchmark image available. Proceeding without benchmark comparison.")
elif benchmark.shape[:2] != img.shape[:2]:
    benchmark = cv2.resize(
        benchmark,
        (img.shape[1], img.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )

# Check the result
print(type(img))        # <class 'numpy.ndarray'>
print(img.shape)        # (height, width, channels)
print(img.dtype)        # usually uint8
print(f"Value range: [{img.min()}, {img.max()}]")

# step #1: preprocess the image (blur + grayscale)
img_blur = cv2.GaussianBlur(img, blur_size, sigma)
img_gray = cv2.cvtColor(img_blur, cv2.COLOR_BGR2GRAY)

# step #2: Global OTSU thresholding
img_trans = np.clip(img_gray.astype(np.float32) - shift, 0, 255).astype(np.uint8) # shift the image to make the shadow darker
threshold = ip.otsu_threshold(img_trans) #<-- custom function to find OTSU threshold
img_thresh = (img_gray < threshold).astype(np.uint8) * 255 

# step #3: Find contours, keep only the largest one
img_cont = ip.keep_largest_contour(img_thresh) #<-- custom function to keep only largest object

# step #4: Remove holes to create 1 continuous region
result = ip.hole_removal(img_cont) #<-- custom function to remove holes

# Save results to /Results
mask_out = (result > 0).astype(np.uint8) * 255 # normalize to 255
if mask_out.ndim == 3:
    mask_out = mask_out.max(axis=2)
mask_path = os.path.join("results", f"{filename}_result.png")
cv2.imwrite(mask_path, mask_out)

# Display each step of the pipeline
im.display([cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
             cv2.cvtColor(img_blur, cv2.COLOR_BGR2RGB),
             img_thresh, img_cont, result],
            ['Original', 'Grayscale + Blur', 'Thresholded', 'Contour', 'Filled (Final)'])


if benchmark is not None:
    mean_dist, diff, superimposed = eval.mean_edge_distance(result, benchmark)
    IoU_score = eval.IoU(result, benchmark)

    im.display([result, benchmark, diff, superimposed],
                    ['Result', 'Benchmark', 'Difference', 'Superimposed, mean distance: {:.2f}'.format(mean_dist)])

    csv_writer = csv.writer(sys.stdout)
    csv_writer.writerow(["Image", "Sigma", "Shift", "Mean edge distance", "Intersection over Union"])
    csv_writer.writerow([image_path, f"{sigma:.2f}", f"{shift:.2f}", f"{mean_dist:.2f}", f"{IoU_score:.2f}"])
else:
    print("No benchmark image available. Skipping evaluation metrics.")

subprocess.run([sys.executable, "platformer.py", image_path, mask_path])