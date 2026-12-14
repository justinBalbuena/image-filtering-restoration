"""
Results (images + filter_tests_summary.csv) are saved in system_tests/results/.
"""
import os
import time

import numpy as np
from PIL import Image

from FinalProject.operations import NOISE, FILTERS, EDGE_DETECTORS, ev_filter_global
from FinalProject.rgb_handling import apply_filter_to_RGB_image
from FinalProject.image_stats import (get_PSNR_between_two_arrays, get_RMSE_between_two_arrays,
                                      get_mean_and_std_of_image_array)
from FinalProject.kernel_loading import load_kernel_from_file

THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
RESULTS_FOLDER = os.path.join(THIS_FOLDER, "system_tests", "results")
TEST_IMAGE = os.path.join(THIS_FOLDER, "system_tests", "Airplane-F16.tif")
MODES = ["rgb", "luminosity"]


def operation(group, name):
    """Finds an operation of the GUI by its menu name."""
    for op in group:
        if op.name == name:
            return op
    raise ValueError(f"No operation called {name}")


def run(image, op, mode, **params):
    """Runs one GUI operation through the color wrapper and returns (result, seconds)."""
    start = time.time()
    result = apply_filter_to_RGB_image(image, op.func, mode, **params)
    return result, time.time() - start


if __name__ == "__main__":
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    np.random.seed(0)

    original = np.array(Image.open(TEST_IMAGE).convert("RGB"))
    Image.fromarray(original).save(os.path.join(RESULTS_FOLDER, "original.png"))
    rows = ["test,noise,mode,operation,PSNR_dB,RMSE,seconds"]

    mean, std = get_mean_and_std_of_image_array(original)
    print(f"Test image: {os.path.basename(TEST_IMAGE)} {original.shape}, mean {mean:.2f}, std {std:.2f}")

    # ---------- noise models (each channel gets its own noise, so noise is added in RGB mode) ---------- #
    gaussian_noisy, _ = run(original, operation(NOISE, "Gaussian Noise"), "rgb", coefficient=0.3)
    impulse_noisy, _ = run(original, operation(NOISE, "Random Impulse Noise"), "rgb", corruption_percent=0.05)
    Image.fromarray(gaussian_noisy).save(os.path.join(RESULTS_FOLDER, "noisy_gaussian_0.3.png"))
    Image.fromarray(impulse_noisy).save(os.path.join(RESULTS_FOLDER, "noisy_impulse_0.05.png"))

    smart_kernel = load_kernel_from_file(os.path.join(THIS_FOLDER, "kernels", "smart_kernel.txt"))

    tests = [
        # (test group, noisy image, noise label, operation, parameters)
        ("gaussian", gaussian_noisy, "Gaussian 0.3σ", operation(FILTERS, "Linear Convolution (3x3 kernel)"), {"kernel": smart_kernel}),
        ("gaussian", gaussian_noisy, "Gaussian 0.3σ", operation(FILTERS, "Mean Filter"), {}),
        ("gaussian", gaussian_noisy, "Gaussian 0.3σ", operation(FILTERS, "Smart Filter"), {}),
        ("gaussian", gaussian_noisy, "Gaussian 0.3σ", operation(FILTERS, "Median Filter"), {}),
        ("gaussian", gaussian_noisy, "Gaussian 0.3σ", operation(FILTERS, "Rank-Order EV (mean)"), {"ev_value": 0}),
        ("gaussian", gaussian_noisy, "Gaussian 0.3σ", operation(FILTERS, "Rank-Order EV (mean), adaptive εv"), {}),
        ("impulse", impulse_noisy, "Impulse 5%", operation(FILTERS, "Median Filter"), {}),
        ("impulse", impulse_noisy, "Impulse 5%", operation(FILTERS, "DRID + Median"), {"rank_value": 2, "threshold_s": 10}),
        ("impulse", impulse_noisy, "Impulse 5%", operation(FILTERS, "Rank-Order ER (median)"), {"er_value": 2}),
        ("impulse", impulse_noisy, "Impulse 5%", operation(FILTERS, "DRID + ER (median)"), {"rank_value": 2, "threshold_s": 10, "er_value": 2}),
    ]

    for noisy, label, group in [(gaussian_noisy, "Gaussian 0.3σ", "gaussian"), (impulse_noisy, "Impulse 5%", "impulse")]:
        for mode in MODES:
            rows.append(f"{group},{label},{mode},Noisy image (no filter),"
                        f"{get_PSNR_between_two_arrays(original, noisy):.2f},{get_RMSE_between_two_arrays(original, noisy):.2f},0")

    for group, noisy, label, op, params in tests:
        for mode in MODES:
            result, seconds = run(noisy, op, mode, **params)
            psnr = get_PSNR_between_two_arrays(original, result)
            rmse = get_RMSE_between_two_arrays(original, result)
            print(f"{label:14s} {mode:10s} {op.name:36s} PSNR {psnr:6.2f} dB  RMSE {rmse:6.2f}  ({seconds:.1f} s)")
            rows.append(f"{group},{label},{mode},{op.name},{psnr:.2f},{rmse:.2f},{seconds:.1f}")
            safe = op.name.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "").replace("+", "plus") \
                .replace("εv", "ev").replace("3x3_kernel", "3x3")
            Image.fromarray(result).save(os.path.join(RESULTS_FOLDER, f"{group}_{mode}_{safe}.png"))

    # ---------- edge detectors and unsharp masking on the clean image (judged visually) ---------- #
    for op, params in [(operation(EDGE_DETECTORS, "Sobel"), {}), (operation(EDGE_DETECTORS, "Laplace 1"), {}),
                       (operation(EDGE_DETECTORS, "Laplace 2"), {}), (operation(FILTERS, "Unsharp Masking"), {"k": 1.5})]:
        for mode in MODES:
            result, seconds = run(original, op, mode, **params)
            m, s = get_mean_and_std_of_image_array(result)
            print(f"{'clean':14s} {mode:10s} {op.name:36s} mean {m:6.2f}  std {s:6.2f}  ({seconds:.1f} s)")
            rows.append(f"clean,none,{mode},{op.name},,,{seconds:.1f}")
            Image.fromarray(result).save(os.path.join(RESULTS_FOLDER, f"clean_{mode}_{op.name.replace(' ', '_')}.png"))

    with open(os.path.join(RESULTS_FOLDER, "filter_tests_summary.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print("Saved results in", RESULTS_FOLDER)
