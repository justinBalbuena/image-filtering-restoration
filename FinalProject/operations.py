"""
This file contains a list of every single operation that the GUI can run on an image (Noise Generation, Filters, Edge Detectors)
Including the parameters that each one needs

The right-click menu and the parameter pop are built from this list

Because of this, adding a new filter only means you need to add one entry here
"""

from dataclasses import dataclass, field

from FinalProject import filters, noise_generation, wiener_restoration
from FinalProject.image_stats import get_std_of_image_array
from FinalProject.wiener_restoration import gaussian_psf


@dataclass
class Param:
    name: str       # This is the keyword argument name that the function expects
    label: str      # text shown in the popup
    kind: str       # "float" "int" "kernal"
    default: object = 0
    minimum: float = 0
    maximum: float = 255
    step: float = 1
    decimals: int = 2
    tip: str = ""   # tooltip shown when hovering over the field

@dataclass
class Operation:
    name: str
    func: object
    params: list = field(default_factory=list)

# =========== These ensure that every function has the form func(2D array, **params) =========== #
def ev_filter_global(image_array, ev_value):
    # 0 means "use the standard deviation of the image"
    if ev_value <= 0:
        ev_value = get_std_of_image_array(image_array)
    return filters.ev_filtering_mean_3x3Kernel_using_2DArray(image_array, ev_value)

def ev_filter_adaptive(image_array):
    return filters.ev_filtering_mean_3x3Kernel_using_2DArray(image_array, 0, adaptive=True)

def frequency_blur_adapter(image_array, psf_size, psf_sigma):
    psf = gaussian_psf(psf_size, psf_sigma)
    return wiener_restoration.blur_image_from_image_array(image_array, psf)

def wiener_adapter(image_array, psf_size, psf_sigma, alpha):
    psf = gaussian_psf(psf_size, psf_sigma)
    return filters.wiener_restore_channel(image_array, psf, alpha)
# =============================================================================================== #

RANK = Param("rank_value", "Rank r", "int", 2, 1, 4, tip="How many ranks from each end count")
THRESHOLD = Param("threshold_s", "Threshold S", "int", 10, 0, 255, tip="Minimum jump in intensity to count as an impulse")
ER = Param("er_value", "εr", "int", 2, 1, 4, tip="Rank interval around the pixel of interest")
PSF_SIZE = Param("psf_size", "PSF Size (odd)", "int", 13, 3, 245, tip="The size of the kernel being used, NxN")
PSF_SIGMA = Param("psf_sigma", "PSF σ (sigma)", "float", 2.0, 0.1, 10.0, 0.1, tip="The sigma value used in creation of the psf kernel")

NOISE = [
    Operation("Gaussian Noise", noise_generation.add_gaussian_noise_to_image_array,
              [Param("coefficient", "Noise std (× image σ)", "float", 0.1, 0.0, 2.0, 0.05, tip="0.1 Means the noise std is 0.1 times the image's standard deviation")]),
    Operation("Random Impulse Noise", noise_generation.apply_impulse_noise_2D_array,
              [Param("corruption_percent", "Corruption Rate (0-1)", "float", 0.05, 0.0, 1.0, 0.01)]),
    Operation("Salt & Pepper Noise", noise_generation.apply_salt_and_pepper_impulse_noise_2D_array,
              [Param("corruption_percent", "Corruption (0-1)", "float", 0.05, 0.0, 1.0, 0.01)]),
    Operation("Blur", frequency_blur_adapter, [PSF_SIZE, PSF_SIGMA])
]

FILTERS = [
    Operation("Linear Convolution (3x3 kernel)", filters.linear_filter_3x3,
              [Param("kernel", "kernel weights", "kernel", "1 2 1\n2 4 2\n1 2 1")]),
    Operation("Mean Filter", filters.mean_filtering),
    Operation("Smart Filter", filters.smart_filter_3D),
    Operation("Median Filter", filters.median_filtering),
    Operation("DRID + Median", filters.diff_rank_impulse_detector_filter_3x3Kernel_using_2DArray, [RANK, THRESHOLD]),
    Operation("Rank-Order EV (mean)", ev_filter_global,
              [Param("ev_value", "εv", "float", 0, 0, 255, 1, 1, tip="0 = use the image's standard deviation")]),
    Operation("Rank-Order EV (mean), adaptive εv", ev_filter_adaptive),
    Operation("Rank-Order ER (median)", filters.er_filtering_median_3x3Kernel_using_2DArray, [ER]),
    Operation("DRID + ER (median)", filters.drid_er_filter_3x3Kernel_using_2DArray, [RANK, THRESHOLD, ER]),
    Operation("Unsharp Masking", filters.unsharp_masking_filter_3x3, [Param("k", "k", "float", 1.5, 0.0, 10.0, 0.1)])
]

EDGE_DETECTORS = [
    Operation("Sobel", filters.sobel_edge_filter),
    Operation("Laplace 1", filters.laplace_One_filter),
    Operation("Laplace 2", filters.laplace_Two_filter)
]

RESTORATION = [
    Operation("Wiener Restoration", wiener_adapter, [PSF_SIZE, PSF_SIGMA, Param("alpha", "alpha", "float", 2.0, 0.01, 10.0, 0.1,
                                                                                 tip="This is the alpha value used for restoration")])
]

# Menu Titles (list of operations, this is used to build the right-click menu popup)
OPERATION_GROUPS = {
    "Add Noise": NOISE,
    "Filter": FILTERS,
    "Edge Detection": EDGE_DETECTORS,
    "Restoration": RESTORATION
}