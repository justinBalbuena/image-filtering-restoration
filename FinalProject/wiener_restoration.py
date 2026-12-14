import os
import numpy as np
from PIL import Image

from FinalProject.filters import ev_filtering_mean_3x3Kernel_using_2DArray, wiener_restore_channel
from FinalProject.image_stats import get_std_of_image_array
from FinalProject.image_stats import get_PSNR_between_two_arrays
from FinalProject.noise_generation import add_gaussian_noise_to_image_array
from FinalProject.rgb_handling import apply_filter_to_RGB_image

# =================== Support Functions =================== #
# matlab's fspecial function recreation
def gaussian_psf(size, sigma):
    """
    Creates a Gaussian blur kernel (PSF = point spread function: what a single bright point
    turns into after blurring), like Matlab's fspecial('gaussian', size, sigma)

    :param size: width/height of the kernel, must be odd so there is a center pixel
    :param sigma: how wide the Gaussian bell is (bigger sigma = more blur)
    :return: size x size kernel whose weights add up to 1
    """
    if size % 2 != 1:
        raise ValueError("Size value should be odd")

    # offsets from the center pixel, e.g. size 5 -> [-2, -1, 0, 1, 2]
    middle_index = size // 2
    offsets = np.arange(-middle_index, middle_index + 1)

    # grid where every cell holds its own x and y offset from the center
    x, y = np.meshgrid(offsets, offsets)

    # Gaussian formula h(x, y) = e^(-(x^2 + y^2) / (2 sigma^2)), computed for the whole grid at once:
    # biggest at the center, falling off smoothly with distance
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))

    # normalization step: weights add up to 1, so blurring doesn't change the image's brightness
    kernel = kernel / np.sum(kernel)
    return kernel

def psf_to_frequency(psf, image_shape):
    """
    Fourier transform H of the PSF, padded to the image size
    Used both to blur the image and to restore it, so both use exactly the same H

    :param psf: the blur kernel (any odd size)
    :param image_shape: (rows, cols) of the image
    :return: H, complex 2D array the same size as the image
    """
    # zero-pad: place the kernel in the top-left corner of an image-sized array of zeros
    kernel_rows, kernel_cols = psf.shape
    zero_padded = np.zeros(image_shape)
    zero_padded[0:kernel_rows, 0:kernel_cols] = psf

    # centers the psf at 0,0 so the result isn't shifted (the one-pixel shift from project 5);
    # the parts that move past the top/left wrap around to the bottom/right, which is where
    # the FFT (which treats the image as repeating) expects them
    zero_padded = np.roll(zero_padded, (-(psf.shape[0] // 2), -(psf.shape[0] // 2)), axis=(0,1))

    # H[0, 0] equals the sum of the PSF (1), and |H| <= 1 everywhere: the blur only weakens frequencies
    return np.fft.fft2(zero_padded)

def estimate_noise_std(image_array):
    """
    Estimates the standard deviation of the noise in an image:
    EV filter the image, then noisy - filtered is approximately the noise

    :param image_array: 2D uint8 numpy array of the noisy image
    :return: estimated noise standard deviation
    """
    # rank-order EV filter with ev = the image's standard deviation (value suggested in lecture 6)
    ev_value = get_std_of_image_array(image_array)
    ev_result = ev_filtering_mean_3x3Kernel_using_2DArray(image_array, ev_value)

    # This gets the estimated noise (the arrays have to be converted into floats first from uint8)
    estimated_STD = np.std(image_array.astype(float) - ev_result.astype(float))

    return estimated_STD

# ========================================================= #

# ==================== Blurring ==================== #
def blur_image_from_image_array(image_array, psf):
    """
    Blurs in the frequency domain
    :param image_array: numpy array of image
    :param psf: blur kernel from gaussian_psf
    :return: blurred image as a uint8 numpy array
    """

    H = psf_to_frequency(psf, image_array.shape)

    # convolution theorem: blurring (convolution) in space = multiplying the spectra, G = F * H
    G = np.fft.fft2(image_array.astype(float)) * H

    # back to an image; the imaginary parts are only tiny rounding errors, so keep the real part
    blurred = np.real(np.fft.ifft2(G))

    return np.round(np.clip(blurred, 0, 255)).astype(np.uint8)
# ================================================== #

# ==================== Wiener Filter ==================== #
def wiener_filter(blurred_array, psf, alpha, k):
    """
    Restores a blurred image with the Wiener filter with regularization:
        F_hat = [ conj(H) / (|H|^2 + alpha * K) ] * G

    :param blurred_array: blurred (and possibly noisy) image as a 2D numpy array
    :param psf: the same blur kernel that blurred the image
    :param alpha: regularization parameter (bigger = more careful, less sharpening)
    :param k: noise-to-signal power ratio, sigma_noise^2 / sigma_image^2
    :return: restored image as a uint8 numpy array
    """
    # H: how much the blur kept of each frequency, G: spectrum of the blurred image
    H = psf_to_frequency(psf, blurred_array.shape)
    G = np.fft.fft2(blurred_array.astype(float))

    # Wiener filter, one value per frequency:
    # - conj(H) / |H|^2 is the same as 1 / H, i.e. "undo the blur" at that frequency
    # - alpha * K keeps the denominator from getting close to 0 where the blur removed a
    #   frequency (H close to 0), so noise there is not amplified
    W = np.conj(H) / (np.abs(H)**2 + alpha * k)

    # apply the filter to every frequency of the blurred image
    f_hat = W * G

    # back to an image, keeping only the real part
    restored = np.real(np.fft.ifft2(f_hat))

    return np.round(np.clip(restored, 0, 255)).astype(np.uint8)
# ======================================================= #


# ==================== Color (one channel at a time) ==================== #
def get_y_channel(rgb_array):
    """Y (luminosity) channel of an RGB image"""
    return np.array(Image.fromarray(rgb_array).convert("YCbCr"))[:, :, 0]


def isnr(original, degraded, restored):
    """ISNR = 10 log10( sum (f - g)^2 / sum (f - f_hat)^2 ), positive = the restored image is closer to the original"""
    f = original.astype(float)
    g = degraded.astype(float)
    f_hat = restored.astype(float)
    return 10 * np.log10(np.sum((f - g) ** 2) / np.sum((f - f_hat) ** 2))
# ======================================================================== #


# ==================== Testing on several images (part II of project 2) ==================== #
def restore_for_alphas(noisy_blurred, psf, alphas, mode):
    """
    Restores one degraded image for every alpha in the list.
    K is estimated only once per channel (the noise estimate is the slow part), then reused for every alpha.

    :param noisy_blurred: blurred + noisy image (2D gray or rows x cols x 3 RGB, uint8)
    :param psf: the blur kernel
    :param alphas: list of alpha values to try
    :param mode: "rgb" (R, G, B restored separately) or "luminosity" (only Y), ignored for gray images
    :return: {alpha: restored image (uint8, same shape as the input)}
    """
    def channel_k(channel):
        sigma_noise = estimate_noise_std(channel)
        return sigma_noise ** 2 / np.var(channel.astype(float))

    results = {}
    if noisy_blurred.ndim == 2:     # grayscale
        K = channel_k(noisy_blurred)
        for alpha in alphas:
            results[alpha] = wiener_filter(noisy_blurred, psf, alpha, K)

    elif mode == "rgb":             # every color channel gets its own K
        K_values = [channel_k(noisy_blurred[:, :, c]) for c in range(3)]
        for alpha in alphas:
            channels = [wiener_filter(noisy_blurred[:, :, c], psf, alpha, K_values[c]) for c in range(3)]
            results[alpha] = np.stack(channels, axis=2)

    elif mode == "luminosity":      # only Y is restored, the same YCbCr conversion as apply_filter_to_RGB_image
        ycbcr = np.array(Image.fromarray(noisy_blurred).convert("YCbCr"))
        K = channel_k(ycbcr[:, :, 0])
        for alpha in alphas:
            restored_ycbcr = ycbcr.copy()
            restored_ycbcr[:, :, 0] = wiener_filter(ycbcr[:, :, 0], psf, alpha, K)
            results[alpha] = np.array(Image.fromarray(restored_ycbcr, mode="YCbCr").convert("RGB"))

    else:
        raise ValueError(f"Unknown mode: {mode}")
    return results


def test_restoration_on_folder(images_folder, results_folder, psf_settings, alphas, noise_coefficient):
    """
    For every image in images_folder and every PSF in psf_settings:
      1. blur the image (all channels) and add Gaussian noise
      2. measure BSNR
      3. restore it with every alpha (gray: once, color: RGB channels and Y channel only)
      4. print PSNR and ISNR for every alpha and the best alpha
    The degraded image and the best restoration of every case are saved in results_folder,
    and every row of the tables is written to results_folder/summary.csv.

    :param psf_settings: list of (psf_size, psf_sigma)
    :param alphas: list of alpha values to try
    :param noise_coefficient: noise std = coefficient x the blurred image's std (per channel)
    """
    os.makedirs(results_folder, exist_ok=True)
    summary_lines = ["image,psf_size,psf_sigma,mode,BSNR_dB,alpha,PSNR_dB,ISNR_dB,best"]

    for file_name in sorted(os.listdir(images_folder)):
        pil_image = Image.open(os.path.join(images_folder, file_name))
        if pil_image.mode in ("L", "I;16", "1"):
            original = np.array(pil_image.convert("L"))
        else:
            original = np.array(pil_image.convert("RGB"))
        image_name = os.path.splitext(file_name)[0]
        is_color = original.ndim == 3

        for psf_size, psf_sigma in psf_settings:
            case_name = f"{image_name}_psf{psf_size}_sigma{psf_sigma:g}"
            psf = gaussian_psf(psf_size, psf_sigma)

            # 1. degrade: blur and noise on every channel (like a real camera)
            np.random.seed(0)
            blurred = apply_filter_to_RGB_image(original, blur_image_from_image_array, "rgb", psf=psf)
            noisy_blurred = apply_filter_to_RGB_image(blurred, add_gaussian_noise_to_image_array, "rgb",
                                                      coefficient=noise_coefficient)
            Image.fromarray(noisy_blurred).save(os.path.join(results_folder, f"{case_name}_degraded.png"))

            # 2. BSNR = 10 log10( variance of the blurred image without noise / variance of the noise added )
            #    (this is a simulation, so the actual noise is known)
            noise_variance = np.var(noisy_blurred.astype(float) - blurred.astype(float))
            BSNR = 10 * np.log10(np.var(blurred.astype(float)) / noise_variance)

            print(f"\n===== {file_name}: PSF {psf_size}x{psf_size}, sigma = {psf_sigma:g} =====")
            print(f"BSNR: {BSNR:.2f} dB   PSNR of the degraded image: "
                  f"{get_PSNR_between_two_arrays(original, noisy_blurred):.2f} dB")

            # 3. + 4. restore for every alpha (color images in both modes)
            modes = ["rgb", "luminosity"] if is_color else ["gray"]
            for mode in modes:
                print(f"  mode: {mode}" if is_color else "")
                print(f"  {'alpha':>8} {'PSNR (dB)':>10} {'ISNR (dB)':>10}")

                restored_by_alpha = restore_for_alphas(noisy_blurred, psf, alphas, mode)
                scores = {}
                for alpha, restored in restored_by_alpha.items():
                    psnr = get_PSNR_between_two_arrays(original, restored)
                    isnr_value = isnr(original, noisy_blurred, restored)
                    scores[alpha] = (psnr, isnr_value)
                    print(f"  {alpha:>8g} {psnr:>10.2f} {isnr_value:>10.2f}")

                best_alpha = max(scores, key=lambda a: scores[a][1])     # alpha with the highest ISNR
                print(f"  Best alpha: {best_alpha:g} (ISNR = {scores[best_alpha][1]:.2f} dB)")
                Image.fromarray(restored_by_alpha[best_alpha]).save(
                    os.path.join(results_folder, f"{case_name}_{mode}_best_alpha{best_alpha:g}.png"))

                for alpha, (psnr, isnr_value) in scores.items():
                    summary_lines.append(f"{file_name},{psf_size},{psf_sigma:g},{mode},{BSNR:.2f},{alpha:g},"
                                         f"{psnr:.2f},{isnr_value:.2f},{'yes' if alpha == best_alpha else ''}")

    with open(os.path.join(results_folder, "summary.csv"), "w") as summary_file:
        summary_file.write("\n".join(summary_lines) + "\n")
    print(f"\nSaved the results and summary.csv in {results_folder}")
# ========================================================================================== #


if __name__ == "__main__":
    psf = gaussian_psf(13, 2.0)
    H = psf_to_frequency(psf, (512, 512))
    print(H[0, 0])  # should be (1+0j)
    print(np.abs(H).max())  # should be 1.0

    original = np.array(Image.open("../grayscale_images_works/Test_Images/BigBen.tif").convert("L"))
    blurred = blur_image_from_image_array(original, psf)
    print(original.mean(), blurred.mean())  # should be almost equal
    Image.fromarray(blurred).save("bigben_blurred.png")

    # print(f"\nPSNR blurred: {get_PSNR_between_two_arrays(original, blurred):.2f} dB")
    #
    # for K in [1e-2, 1e-4, 1e-6]:
    #     restored = wiener_filter(blurred, psf, 1.0, K)
    #     psnr = get_PSNR_between_two_arrays(original, restored)
    #     print(f"K = {K:g}: PSNR restored = {psnr:.2f} dB")
    #     Image.fromarray(restored).save(f"bigben_restored_K{K:g}.png")

    # ===================== Step 3: add noise and estimate K ===================== #
    np.random.seed(0)          # same noise on every run, so the results can be reproduced
    NOISE_COEFFICIENT = 0.02    # noise std = 0.02 x the blurred image's std (deblurring is very sensitive to noise)
    noisy_blurred = add_gaussian_noise_to_image_array(blurred, NOISE_COEFFICIENT)
    Image.fromarray(noisy_blurred).save("bigben_blurred_noisy.png")

    true_noise_std = np.std(noisy_blurred.astype(float) - blurred.astype(float))   # the noise actually added
    estimated_noise_std = estimate_noise_std(noisy_blurred)

    image_variance = np.var(noisy_blurred.astype(float))
    K = estimated_noise_std ** 2 / image_variance    # noise-to-signal power ratio

    print("\n===== Step 3: noise estimate =====")
    print(f"True noise std:      {true_noise_std:.2f}")
    print(f"Estimated noise std: {estimated_noise_std:.2f}")
    print(f"Image variance:      {image_variance:.2f}")
    print(f"K = sigma_noise^2 / sigma_image^2 = {K:.6f}")

    # ===================== Step 4: Wiener restoration ===================== #
    ALPHA = 1.0
    restored = wiener_filter(noisy_blurred, psf, ALPHA, K)
    Image.fromarray(restored).save("bigben_restored_noisy.png")

    print("\n===== Step 4: Wiener restoration (alpha = 1) =====")
    print(f"PSNR noisy blurred: {get_PSNR_between_two_arrays(original, noisy_blurred):.2f} dB")
    print(f"PSNR restored:      {get_PSNR_between_two_arrays(original, restored):.2f} dB")

    # ===================== Steps 5 + 6: BSNR, ISNR and the best alpha on several test images ===================== #
    THIS_FOLDER = os.path.dirname(os.path.abspath(__file__))
    test_restoration_on_folder(
        images_folder=os.path.join(THIS_FOLDER, "task2_part2", "base_images"),
        results_folder=os.path.join(THIS_FOLDER, "task2_part2", "results"),
        psf_settings=[(7, 1.0), (13, 2.0)],                 # (PSF size, sigma): a mild and a strong blur
        alphas=[0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
        noise_coefficient=NOISE_COEFFICIENT,
    )

    # ===================== Step 7: color image, RGB channels vs Y channel only ===================== #
    color_original = np.array(Image.open("../project7/IMAGES FOR HW7/Pepper.tif").convert("RGB"))
    COLOR_ALPHA = 2.0

    # degrade: the blur and the noise affect all three color channels (like a real camera)
    np.random.seed(0)
    color_blurred = apply_filter_to_RGB_image(color_original, blur_image_from_image_array, "rgb", psf=psf)
    color_noisy_blurred = apply_filter_to_RGB_image(color_blurred, add_gaussian_noise_to_image_array, "rgb",
                                                    coefficient=NOISE_COEFFICIENT)
    Image.fromarray(color_noisy_blurred).save("pepper_blurred_noisy.png")

    # restore: every channel gets its own noise estimate and K inside wiener_restore_channel
    print("\n===== Step 7: color restoration (Pepper.tif) =====")
    print("Restoring R, G and B channels separately...")
    color_restored_rgb = apply_filter_to_RGB_image(color_noisy_blurred, wiener_restore_channel, "rgb",
                                                   psf=psf, alpha=COLOR_ALPHA)
    print("Restoring the Y channel only...")
    color_restored_y = apply_filter_to_RGB_image(color_noisy_blurred, wiener_restore_channel, "luminosity",
                                                 psf=psf, alpha=COLOR_ALPHA)
    Image.fromarray(color_restored_rgb).save("pepper_restored_rgb.png")
    Image.fromarray(color_restored_y).save("pepper_restored_y.png")

    # PSNR per channel and for Y, plus ISNR over the whole image
    print(f"{'':28s}{'R':>8}{'G':>8}{'B':>8}{'Y':>8}{'ISNR':>8}")
    original_y = get_y_channel(color_original)
    for label, result in [("Noisy blurred", color_noisy_blurred),
                          ("Restored, RGB channels", color_restored_rgb),
                          ("Restored, Y channel only", color_restored_y)]:
        channel_psnrs = [get_PSNR_between_two_arrays(color_original[:, :, c], result[:, :, c]) for c in range(3)]
        y_psnr = get_PSNR_between_two_arrays(original_y, get_y_channel(result))
        isnr_text = "-" if result is color_noisy_blurred else f"{isnr(color_original, color_noisy_blurred, result):.2f}"
        print(f"{label:28s}" + "".join(f"{v:8.2f}" for v in channel_psnrs) + f"{y_psnr:8.2f}{isnr_text:>8}")
