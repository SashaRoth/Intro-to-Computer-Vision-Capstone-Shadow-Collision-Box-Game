# standard imports
import os
import sys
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
full_run = True # set to False for parameter sweep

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
mean = np.mean(img_gray)
std = np.std(img_gray)

# step #2: Global OTSU thresholding
threshold = ip.otsu_threshold(img_gray) #<-- custom function to find OTSU threshold
img_thresh = (img_gray < threshold).astype(np.uint8) * 255 

# step #3: Find contours, keep only the largest one
img_cont = ip.keep_largest_contour(img_thresh) #<-- custom function to keep only largest object

# step #4: Remove holes to create 1 continuous region
result = ip.hole_removal(img_cont) #<-- custom function to remove holes

# Save results to /Results
if full_run: # image saves skipped in parameter sweep
    mask_out = (result > 0).astype(np.uint8) * 255 # normalize to 255
    if mask_out.ndim == 3:
        mask_out = mask_out.max(axis=2)
    mask_path = os.path.join("results", f"{filename}_baseline.png")
    cv2.imwrite(mask_path, mask_out)

# Display each step of the pipeline
if full_run: # prints skipped in parameter sweep
    im.display([img, img_gray, img_thresh, img_cont, result],
                ['Original', 'Grayscale', 'Thresholded', 'Contour', 'Filled (Final)'])


if benchmark is not None:
    mean_dist, diff, superimposed = eval.mean_edge_distance(result, benchmark)
    IoU_score = eval.IoU(result, benchmark)

    if full_run: # prints skipped in parameter sweep
        im.display([result, benchmark, diff, superimposed],
                        ['Result', 'Benchmark', 'Difference', 'Superimposed, mean distance: {:.2f}'.format(mean_dist)])
        
    print([image_path, "0", "0", f"{mean:.2f}", f"{std:.2f}", f"{mean_dist:.2f}", f"{IoU_score:.2f}"]) # print results
    
else:
    if full_run: # prints skipped in parameter sweep
        print("No benchmark image available. Skipping evaluation metrics.")

if full_run: # game skipped in parameter sweep
    subprocess.run([sys.executable, "platformer.py", image_path, mask_path])