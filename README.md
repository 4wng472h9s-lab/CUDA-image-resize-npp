# CUDA NPP Aerial Image Resizer & Edge Sharpener

A GPU-accelerated C++17 batch image-processing pipeline built with **NVIDIA Performance Primitives (NPP)** and **FreeImage**. It reads aerial imagery of arbitrary resolution and color depth from `./input_images`, converts them to 8-bit grayscale on the GPU, resizes them to **512×512**, applies user-configurable **Laplacian edge sharpening**, and exports uncompressed `.tiff` files to `./output_images`.

---

## Features

- **GPU-Accelerated Pipeline (CUDA NPPI):**
  - **Color Conversion (`nppiColorToGray_8u_C3C1R`):** Converts 24-bit BGR images to 8-bit grayscale on the GPU using ITU-R BT.601 luminance weights (`0.114 B + 0.587 G + 0.299 R`).
  - **Resizing (`nppiResize_8u_C1R`):** Scales images to `512×512` using bilinear interpolation (`NPPI_INTER_LINEAR`).
  - **Edge Sharpening (`nppiFilter32f_8u_C1R`):** Applies a parameterized 3×3 4-neighbor Laplacian kernel across the interior ROI while preserving the 1-pixel border.
- **Interactive Sharpening Control:** Prompts the user for a sharpening intensity \(\alpha \in [0, 6]\) (`0` = no sharpening, `6` = extreme sharpening) and tags output filenames accordingly (e.g., `2.2.18_512_sharp1.5.tiff`).
- **Google C++ Style & RAII Safety:** Uses `std::unique_ptr` custom deleters (`ScopedBitmap`, `ScopedCudaFloat`) to guarantee leak-free host and device cleanup.

---

## Sharpening Kernel Math

The 3×3 convolution kernel is dynamically constructed from the user-supplied parameter α:

\[K(\alpha) = \begin{bmatrix} 0 & -\alpha & 0 \\ -\alpha & 1 + 4\alpha & -\alpha \\ 0 & -\alpha & 0 \end{bmatrix}\]

Because all kernel weights sum to 1, overall image brightness remains unchanged while high-frequency edges are enhanced proportionally to α.

---

## Project Structure

```text
Resize-aerials/
├── input_images/       # Place source images (.tiff, .png, .jpg, .pgm) here
├── output_images/      # Processed 512x512 grayscale .tiff outputs appear here
├── resize_npp.cpp      # Main CUDA NPPI pipeline source file
├── Makefile            # Build, run, format, and clean targets
└── README.md           # Project documentation
```

---

## Prerequisites

- **NVIDIA GPU** with CUDA support
- **CUDA Toolkit** (tested with CUDA 11.3 / Driver 12.6) including NPP libraries (`libnppig`, `libnppisu`, `libnppicc`, `libnppif`, `libnppidei`, `libnppc`)
- **NVIDIA CUDA Samples Common Headers** (`UtilNPP`, `helper_cuda.h`)
- **FreeImage** (`libfreeimage`)
- **C++17-compatible compiler** (`g++` / `nvcc`)

---

## Build & Run

1. **Compile the executable:**
   ```bash
   make
   ```
   *(If your CUDA toolkit or sample headers are in custom locations, override them at build time: `make CUDA_PATH=/usr/local/cuda COMMON_DIR=/path/to/Common`.)*

2. **Run the pipeline:**
   ```bash
   ./resize_npp
   ```
   When prompted, enter a sharpening value between `0` and `6`:
   ```text
   Please specify the degree of sharpening (0 = no sharpening; 6 = extreme sharpening): 1.5
   ```

3. **Clean build artifacts and generated outputs:**
   ```bash
   make clean
   ```
