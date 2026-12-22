# Computer Vision and Image Processing

Projects for the university course SIGK (*Sztuczna inteligencja w grafice komputerowej*, artificial intelligence in computer graphics).

**Authors:** Natalia Choszczyk, Mikołaj Rowicki

| # | Project | Method |
|---|---|---|
| 1 | [Image modification](#1-image-modification) | U-Net |
| 2 | [Low light enhancement](#2-low-light-enhancement) | U-Net with a global branch |
| 3 | [Neural rendering](#3-neural-rendering) | Conditional GAN |
| 4 | [3D mesh compression](#4-3d-mesh-compression) | Graph network and QEM simplification |
| 5 | [Stickman animation](#5-stickman-animation) | Diffusion model with a transformer |

Each project has a full report in Polish in its `SUMMARY.md` file. The training runs on Kaggle, and [KAGGLE.md](KAGGLE.md) describes the method. All results are from the test sets. The arrows show if a higher (↑) or a lower (↓) value is better.

## 1. Image modification

One U-Net architecture does two tasks: super-resolution (×4 and ×8) and the removal of Gaussian noise. The network does not make the image from zero. It predicts a correction of the input image, so the training is fast and stable. The data is 256×256 patches from the DIV2K dataset.

The network is better than the baseline methods in all tasks. The advantage is larger for denoising, because a small image has lost a part of the details.

| Task | Method | PSNR [dB] ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| Super-resolution ×4 | bicubic interpolation | 29.58 | 0.771 | 0.383 |
| | **U-Net** | **31.08** | **0.819** | **0.259** |
| Super-resolution ×8 | bicubic interpolation | 26.62 | 0.627 | 0.557 |
| | **U-Net** | **27.65** | **0.677** | **0.423** |
| Denoising, σ = 0.01 | bilateral filter | 41.90 | 0.979 | 0.014 |
| | **U-Net** | **45.24** | **0.990** | **0.007** |
| Denoising, σ = 0.03 | bilateral filter | 34.81 | 0.906 | 0.070 |
| | **U-Net** | **39.43** | **0.966** | **0.035** |

[Full report](01-image-modification/SUMMARY.md)

**Super-resolution ×4**

<img src="01-image-modification/sr_results/comparison_x4.png" width="650" alt="Super-resolution: input, bicubic interpolation, network and original">

**Denoising, σ = 0.03**

<img src="01-image-modification/denoise_results/comparison_sigma_0.03.png" width="650" alt="Denoising: noisy image, bilateral filter, two networks and original">

## 2. Low light enhancement

The network restores a dark photo with noise. We make the dark photos from RAW files of the RAISE dataset: a simulation decreases the exposure by 3 EV and adds the noise of the camera sensor.

The network must also estimate the brightness of the scene, and a small patch does not show it. Thus we add a global branch, which sees a small version of the full photo. This branch gives the largest improvement: 4.3 dB PSNR.

| Method | PSNR [dB] ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| histogram equalization | 11.31 | 0.152 | 1.077 |
| **U-Net with a global branch** | **26.00** | **0.716** | **0.271** |

[Full report](02-low-light-enhancement/SUMMARY.md)

<img src="02-low-light-enhancement/results/train-v2a/comparison.png" width="650" alt="Low light enhancement: dark input, network and ground truth">

## 3. Neural rendering

A conditional GAN replaces the Phong lighting model. It gets the parameters of a scene and draws a 128×128 image of a sphere. The parameters are the positions of the sphere and the light, the color and the shininess.

The form of the input is the most important decision. The network gets the parameters relative to the camera, and not the raw coordinates. The network also works in the renderer of the task, next to the Phong image.

| Method | FLIP ↓ | LPIPS ↓ | SSIM ↑ | Hausdorff [px] ↓ |
|---|---:|---:|---:|---:|
| **GAN** | **0.00074** | **0.00099** | **0.9995** | **1.50** |

[Full report](03-rendering/SUMMARY.md)

<img src="03-rendering/results/summary/render_pairs.png" width="650" alt="Neural rendering: Phong model, network, zoom and difference">

## 4. 3D mesh compression

The method decreases a 3D mesh from ModelNet10 to approximately 10% of its faces. A small graph network gives a weight to each vertex of the original mesh. The QEM algorithm of MeshLab then keeps the vertices with a large weight longer.

The baseline is the function `decimate_mesh` of the task, which also uses QEM. Most of the improvement comes from MeshLab, and the network helps on some meshes. The table shows the mean of 10 test meshes.

| Method | Chamfer (vertices) ↓ | Chamfer (surface) ↓ | Angular RMSE ↓ | Compression ratio ↑ |
|---|---:|---:|---:|---:|
| `decimate_mesh` | 27.85 | 292.6 | 57.2° | 5.48 |
| MeshLab without the network | 11.87 | 55.9 | 53.1° | **9.22** |
| **MeshLab with the network** | **11.03** | **31.7** | **52.1°** | 9.21 |

[Full report](04-compression/SUMMARY.md)

<img src="04-compression/results/summary/test-meshes-meshlab-2.png" width="650" alt="Mesh compression: original, QEM of the task, MeshLab and MeshLab with the network">

## 5. Stickman animation

A diffusion model generates a 2-second animation of a stickman from a text, for example "a person jumps". It knows two motions: walk and jump. An animation has 48 frames and 15 joints in 3D. The data comes from the CMU Motion Capture dataset.

The model is a transformer that predicts the clean motion from a motion with noise. The table compares the generated motions with real motions of the train set. The test set has 9 other persons. The metrics of the two groups are similar.

| Motion | Source | FMD ↓ | MPJPE [mm] ↓ | Variance [cm²] |
|---|---|---:|---:|---:|
| walk | real train motions | 5.0 | 148.7 | 437.9 |
| | **model** | **5.6** | **152.8** | **400.7** |
| jump | real train motions | 18.5 | 236.9 | 475.0 |
| | **model** | **14.8** | **229.7** | **462.3** |

[Full report](05-stick-animation/SUMMARY.md)

**Generated walk**

<img src="05-stick-animation/results/figures-v2/examples-walk.gif" width="650" alt="Three generated walk animations">

**Generated jump**

<img src="05-stick-animation/results/figures-v2/examples-jump.gif" width="650" alt="Three generated jump animations">
