import numpy as np
from PIL import Image

def apply_filter_to_RGB_image(img, func, mode, **params):
    """

    :param img: image array, 2d or 3d
    :param func: the specific function to be used
    :param mode: rgb notifier
    :param params: the required parameters for the function
    :return:
    """
    if img.ndim == 2: # if the image is grayscale
        return func(img, **params).astype(np.uint8)

    if mode == "rgb":
        channels = []
        for c in range(3):
            channels.append(func(img[:, :, c], **params))
        return np.stack(channels, axis=2).astype(np.uint8)

    if mode == "luminosity":
        ycbcr_array = np.array(Image.fromarray(img).convert("YCbCr"))

        ycbcr_array[:, :, 0] = func(ycbcr_array[:, :, 0], **params)

        return np.array(Image.fromarray(ycbcr_array, mode="YCbCr").convert("RGB"))

    raise ValueError(f"Unknown Mode: {mode}")