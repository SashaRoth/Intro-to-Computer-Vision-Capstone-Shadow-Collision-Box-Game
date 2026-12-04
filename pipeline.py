# standard imports
import os
import sys
import cv2
import numpy as np
import subprocess
from skimage.filters import threshold_otsu, threshold_local

# custom imports
import cvat
import image_processing as ip
import image_manipulation as im
import evaluation as eval

# parameters
image_argument = sys.argv[1] if len(sys.argv) > 1 else "testshadow"
shift = float(sys.argv[2]) if len(sys.argv) > 2 else 35
sigma = float(sys.argv[3]) if len(sys.argv) > 3 else None
full_run = True  # set to False for parameter sweep
OTSU = "global"  # set to "local" for local OTSU thresholding

filename, extension = os.path.splitext(os.path.basename(image_argument))
img, image_path = im.get(image_argument)
benchmark = cvat.load_image(filename)

if benchmark is None:
    if full_run:
        print("No benchmark image available. Proceeding without benchmark comparison.")
elif benchmark.shape[:2] != img.shape[:2]:
    benchmark = cv2.resize(
        benchmark,
        (img.shape[1], img.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )

# Check the result
if full_run: # metric prints skipped in parameter sweep
    print(type(img))        # <class 'numpy.ndarray'>
    print(img.shape)        # (height, width, channels)
    print(img.dtype)        # usually uint8
    print(f"Value range: [{img.min()}, {img.max()}]")

# step #1: preprocess the image (grayscale + blur)
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

std = np.std(img_gray)
mean = np.mean(img_gray)
if sigma is None:
    sigma = np.clip(int(28.17 - 0.2015 * mean), 1, 10)
blur_size = (int(sigma*6+1), int(sigma*6+1))

img_blur = cv2.GaussianBlur(img_gray, blur_size, sigma)

# step #2: Global OTSU thresholding
img_trans = np.clip(img_gray.astype(np.float32) - shift, 0, 255).astype(np.uint8) # shift the image to make the shadow darker
if OTSU == "global":
    threshold = ip.otsu_threshold(img_trans) #<-- custom function to find OTSU threshold
    img_thresh = (img_gray < threshold).astype(np.uint8) * 255
elif OTSU == "local":
    local = threshold_local(img_gray, block_size=301, offset=-5)
    img_thresh = (img_gray < local).astype(np.uint8) * 255
else:
    raise ValueError("OTSU parameter must be either 'global' or 'local'.")

# step #3: Find contours, keep only the largest one
img_cont = ip.keep_largest_contour(img_thresh) #<-- custom function to keep only largest object

# step #4: Remove holes to create 1 continuous region
result = ip.hole_removal(img_cont) #<-- custom function to remove holes

# Save results to /Results
if full_run: # image saves skipped in parameter sweep
    mask_out = (result > 0).astype(np.uint8) * 255 # normalize to 255
    if mask_out.ndim == 3:
        mask_out = mask_out.max(axis=2)
    mask_path = os.path.join("results", f"{filename}_result.png")
    cv2.imwrite(mask_path, mask_out)

# Display each step of the pipeline
if full_run: # prints skipped in parameter sweep
    im.display([img, img_blur, img_thresh, img_cont, result],
                ['Original', 'Grayscale + Blur', 'Thresholded', 'Contour', 'Filled (Final)'])


if benchmark is not None:
    mean_dist, diff, superimposed = eval.mean_edge_distance(result, benchmark)
    IoU_score = eval.IoU(result, benchmark)

    if full_run: # prints skipped in parameter sweep
        im.display([result, benchmark, diff, superimposed],
                        ['Result', 'Benchmark', 'Difference', 'Superimposed, mean distance: {:.2f}'.format(mean_dist)])
        
    print([image_path, f"{sigma:.2f}", f"{shift:.2f}", f"{mean:.2f}", f"{std:.2f}", f"{mean_dist:.2f}", f"{IoU_score:.2f}"]) # print results
    
else:
    if full_run: # prints skipped in parameter sweep
        print("No benchmark image available. Skipping evaluation metrics.")

if full_run: # game skipped in parameter sweep
    subprocess.run([sys.executable, "platformer.py", image_path, mask_path])