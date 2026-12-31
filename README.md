# 3D Structured Light Reconstruction Pipeline

A Computer Vision project that reconstructs 3D meshes from multi-view photographs using structured light (Gray code) scanning.

## Overview

Given a series of images captured from a stereo scanning setup—consisting of an object on a calibration checkerboard against a monotone green background with projected Gray code patterns—this pipeline calibrates the cameras, decodes pixel correspondences, triangulates a 3D point cloud, and generates a smoothed triangular mesh.

For this demo, the pipeline was tested on scans of a **koi fish** model.

!\[Koi fish scanning setup on calibration checkerboard](assets/fig1\_setup.png)

## Dataset \& Capture Setup

* **Scans ("Grabs"):** 4 grabs from different angles around the object.
* **Cameras:** 2 camera positions (left and right stereo views) per grab.
* **Images per Set:** 20 horizontal \& vertical Gray code images + 20 inverse images = 40 structured light images per camera.
* **Total per Grab:** 84 images (including 4 unlit images for masking and calibration).
* **Resolution:** $1920 \\times 1980$ pixels.

!\[Example Gray code pattern and its inverse](assets/fig2\_graycode.png)
*Figure 2: Example of a projected Gray code pattern alongside its inverse.*

## Reconstruction Pipeline

All core algorithms in `pipeline.py` were modularized and parameterized (with functions labeled according to whether they were written from scratch or imported).

1. **Camera Calibration**

   * *Intrinsics:* Computed using OpenCV's `calibrateCamera`.
   * *Extrinsics:* Calculated using checkerboard 2D-to-3D reprojection from the stereo views, optimizing selected extrinsic parameters via least squares regression on the first grab (`grab0`).
2. **Gray Code Decoding**

   * Converts structured light images to grayscale and compares each Gray code image against its inverse to extract a 10-bit code per pixel.
   * Converts Gray code $\\rightarrow$ binary $\\rightarrow$ decimal to build correspondence images.
   * Generates a confidence mask by thresholding the intensity difference between an image and its inverse.
3. **3D Point Cloud Reconstruction**

   * Combines horizontal and vertical decimal code images to find unique pixel correspondences between the left and right cameras.
   * Triangulates matched 2D coordinates into a 3D point cloud using the calibrated camera parameters.
4. **Mesh Creation \& Cleaning**

   * Prunes outliers manually via bounding-box limits inspected from 3D/2D scatter plots.
   * Applies **Delaunay triangulation** on the pruned 2D points, removing triangles with overly long edges.
   * Fills remaining holes using `trimesh.repair.fill\_holes`.
   * Smooths the surface with **Laplacian smoothing** (averaging each vertex with its neighbors).

## Results

### Before Smoothing

Without bounding-box pruning or smoothing, the raw mesh from `grab0` was noisy and difficult to recognize, though the general outline and scale texture were captured.

!\[Raw unsmoothed koi fish mesh](assets/fig3\_raw\_mesh.png)
*Figure 3: Koi fish mesh without any smoothing.*

!\[Point cloud views, decoded values, and decoded mask](assets/fig4\_point\_cloud.png)
*Figure 4: Point cloud views (3D, XZ, XY), mixed decoded values, and decoded mask for `grab0`.*

### After Pruning \& Smoothing

After applying bounding-box limits, 3 rounds of custom Laplacian smoothing (weight $= 0.2$), and 3 additional rounds of Laplacian smoothing in MeshLab, the reconstructed koi fish surfaces turned out clean and well-defined.

|Smoothed `grab0` Mesh|Smoothed `grab1` Mesh (MeshLab)|
|:-:|:-:|
|!\[Smoothed grab0 mesh](assets/fig5\_smoothed\_grab0.png)|!\[Smoothed grab1 mesh in MeshLab](assets/fig6\_smoothed\_grab1.png)|
|*3 rounds of custom Laplacian smoothing (weight $= 0.2$) + 3D pruning.*|*3 rounds of custom smoothing + 3 rounds of MeshLab Laplacian smoothing.*|

## Code Notes

* `pipeline.py` — Main entry point containing the full end-to-end reconstruction pipeline.
* Functions inside `pipeline.py` are explicitly labeled as either written from scratch or adapted/imported.

## Current Limitations \& Future Work

Due to time constraints, multi-view **mesh alignment** and color texturing were not completed. Moving forward, key improvements include:

* **Full Pipeline Completion:** Implement mesh alignment across grabs and project color textures onto the final 3D mesh.
* **Automated Outlier Pruning:** Replace manual bounding-box inspection with statistical outlier removal (e.g., k-nearest neighbors) and automatic floor pruning using the checkerboard plane.
* **Automated Alignment:** Detect 3D correspondence points automatically instead of relying on manual clicking.
* **Improved Capture Lighting:** Higher-contrast, even lighting without harsh shadows to reduce unrecoverable holes in the decoded masks.
* **Plane-Projection Smoothing:** Experiment with projecting local outliers onto fitted planes for cleaner surface reconstruction.

