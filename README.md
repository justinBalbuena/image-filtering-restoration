# Image Filtering and Restoration System

Final project for CMPG767 – Digital Image Processing (Manhattan University), by Justin Balbuena.

A desktop application for adding noise to images, filtering them with linear and nonlinear spatial
filters, detecting edges, and restoring blurred images with the Wiener filter with regularization
(Project 3 + Project 2 = Project 9 of the course).

## Features

- Drag and drop any number of images onto the canvas; right-click an image for every operation
- **Add Noise:** Gaussian, random impulse, salt & pepper, Gaussian blur (frequency domain)
- **Filters:** linear 3×3 convolution (kernel typed in or loaded from a text file), mean, smart,
  median, DRID + median, rank-order EV (fixed and adaptive εv), rank-order ER, DRID + ER, unsharp masking
- **Edge detection:** Sobel, Laplace 1, Laplace 2
- **Restoration:** Wiener filter, F̂ = H* / (|H|² + αK) · G, with K estimated from the image
- Color images processed per RGB channel or on the luminosity (Y) channel only
- Statistics panel: mean, standard deviation, RMSE and PSNR compared with the original image
- Slow filters run in a background thread so the window stays responsive

## Running

```
pip install -r requirements.txt
python run_app.py
```

## Building a Windows .exe

```
pip install pyinstaller
pyinstaller --name ImageFilteringApp --windowed --onefile --add-data "FinalProject\kernels;kernels" run_app.py
```

The program is created in `dist\ImageFilteringApp.exe`.

## Project structure

| File | Contents |
|---|---|
| `FinalProject/filters.py` | Spatial filters, edge detectors, per-channel Wiener restoration |
| `FinalProject/wiener_restoration.py` | Gaussian PSF, frequency-domain blur, noise estimation, Wiener filter, α tests |
| `FinalProject/noise_generation.py` | Gaussian, impulse and salt & pepper noise |
| `FinalProject/image_stats.py` | Mean, standard deviation, MSE, RMSE, PSNR |
| `FinalProject/rgb_handling.py` | Applies a 2D operation to RGB channels or to luminosity only |
| `FinalProject/kernel_loading.py` | Reads a 3×3 kernel from a text file |
| `FinalProject/operations.py` | Every operation in the GUI with its parameters |
| `FinalProject/main_window.py`, `parameter_dialog.py` | The GUI (PySide6) |
| `FinalProject/system_tests.py` | Test run of every filter in both color modes |
| `FinalProject/kernels/` | Example kernel files |

## Use of AI

As allowed by the course, an AI assistant (Claude) was used for the GUI, input/output and program
framework, test scripts, and explanations. The image processing algorithms were written by me.
