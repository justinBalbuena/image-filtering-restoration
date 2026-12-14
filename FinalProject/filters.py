import numpy as np
from PIL import Image

from FinalProject.image_stats import get_std_of_image_array


# ======== mirrorImage.m as Translated by claude ======= #
def mirror_image(image_array, kernel):
    """
    Direct Python translation of the professor's mirrorImage.m.

    :param image_array: a 2D numpy array (the grayscale image to pad)
    :param kernel: the filter kernel size this padding is being built for (3, 5, or 7)
    :return: C, the mirror-padded 2D array
    """
    C = image_array.copy()
    row_size, col_size = C.shape  # MATLAB: rowSize = imSize(1); colSize = imSize(2);

    # get the right size mirror depending on the size of the window
    if kernel == 3:
        mirror = 3
    if kernel == 5:
        mirror = 4
    if kernel == 7:
        mirror = 5

    # --- this section mirrors the top and left ---
    diff = 1  # used to help grab the right row/column for mirroring of different size windows
    for l in range(3, mirror + 1):  # MATLAB "for l = 3:mirror" is inclusive of 'mirror'
        # C = [ C(1:rowSize, l-diff) C ];   (MATLAB is 1-indexed, so subtract 1 for Python)
        col_index = (l - diff) - 1
        new_column = C[0:row_size, col_index:col_index + 1]
        C = np.hstack((new_column, C))
        col_size = col_size + 1

        # C = [ C(l-diff, 1:colSize); C ];  -- note this reads the ROW at the same (l-diff)
        # index, but now against the just-updated C (which has the new column already added)
        row_index = (l - diff) - 1
        new_row = C[row_index:row_index + 1, 0:col_size]
        C = np.vstack((new_row, C))
        row_size = row_size + 1

        diff = diff - 1

    # --- this section mirrors the bottom and right ---
    diff = 0  # used to grab the correct row/column, which changes with each increase in size
    for t in range(1, (mirror - 2) + 1):
        # C = [C C(1:rowSize, colSize - t - diff)];
        col_index = (col_size - t - diff) - 1
        new_column = C[0:row_size, col_index:col_index + 1]
        C = np.hstack((C, new_column))
        col_size = col_size + 1
        diff = diff + 1

    diff = 0
    for s in range(1, (mirror - 2) + 1):
        # C = [C ; C(rowSize - s - diff, 1:colSize)];
        row_index = (row_size - s - diff) - 1
        new_row = C[row_index:row_index + 1, 0:col_size]
        C = np.vstack((C, new_row))
        row_size = row_size + 1
        diff = diff + 1

    return C
# ====================================================== #

def mean_filtering(image_array):
    """

    :param image_array:
    :return:
    """
    rows, cols = image_array.shape

    padded_image = mirror_image(image_array, kernel=3).astype(float)

    # empty filtered_image in the shape of the base image without the border padding
    filtered_image = np.zeros((rows, cols))

    for x in range(rows):
        for y in range(cols):
            # Once again, numpy makes life a lot easier
            # This syntax allows you to (for 2d numpy arrays) to essentially pick out a matrix of values that
            # you decided the size of [startRow:endRow-1, startCol:endCol-1]
            # One alternative if you're not using numpy here is to manually add each value in that 3x3,
            # which wouldn't be difficult, but definitely wouldn't be as readable
            neighborhood_matrix = padded_image[x : x+3, y : y+3]

            filtered_image[x, y] = np.sum(neighborhood_matrix) / 9

    filtered_image = np.clip(filtered_image,0, 255)
    return filtered_image.astype(np.uint8)

def median_filtering(image_array):
    """

    :param image_array: 2D numpy array of an image
    :return: returns an image filtered through median filtering
    """
    rows, cols = image_array.shape

    padded_image = mirror_image(image_array, kernel=3).astype(float)

    # empty filtered_image in the shape of the base image without the border padding
    filtered_image = np.zeros((rows, cols))

    for x in range(rows):
        for y in range(cols):
            neighborhood_matrix = padded_image[x: x + 3, y: y + 3]

            # sorts the flattened array from least to greatest without affecting the original neighborhood_matrix

            filtered_image[x, y] = np.median(neighborhood_matrix)

    filtered_image = np.clip(filtered_image, 0, 255)
    return filtered_image.astype(np.uint8)

def smart_filter_3D(image_array):
    """

    :param image_array:
    :return:
    """
    rows, cols = image_array.shape
    padded_image = mirror_image(image_array, kernel=3).astype(float)
    filtered_image = np.zeros((rows, cols))

    smart_kernel = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ], dtype=float)
    kernel_sum = smart_kernel.sum() # The sum of the kernel itself, this will equal 16

    for x in range(rows):
        for y in range(cols):
            neighborhood_matrix = padded_image[x : x+3, y : y+3]

            weighted_sum = np.sum(neighborhood_matrix * smart_kernel)
            filtered_image[x, y] = weighted_sum / kernel_sum

    filtered_image = np.clip(filtered_image, 0, 255)
    return filtered_image.astype(np.uint8)

def linear_filter_3x3(image_array, kernel):
    """
    :param image_array: the image to filter
    :param kernel: a 3x3 numpy array of chosen filter weights
    :return: the filtered image
    """
    rows, cols = image_array.shape
    padded_image = mirror_image(image_array, kernel=3).astype(float)
    filtered_image = np.zeros((rows, cols))

    kernel_sum = kernel.sum() # The sum of the kernel itself, this will equal 16
    if kernel_sum == 0:
        kernel_sum = 1

    for x in range(rows):
        for y in range(cols):
            neighborhood_matrix = padded_image[x : x+3, y : y+3]

            weighted_sum = np.sum(neighborhood_matrix * kernel)
            filtered_image[x, y] = weighted_sum / kernel_sum

    filtered_image = np.clip(filtered_image, 0, 255)
    return filtered_image.astype(np.uint8)

# ========================= Diff Rank Impulse Detector 3x3 ========================= #
def diff_rank_impulse_detector_filter_3x3Kernel_using_2DArray(image_array, rank_value, threshold_s):
    """

    :param image_array: 2D numpy array of an image
    :param rank_value: how many ranks from each end count as suspcious
    :param threshold_s: the minimum jump in intensity for a pixel to be determined as an impulse
    :return: an image filtered through differential rank impulse detection
    """
    rows, cols = image_array.shape
    padded_corrupt_image = mirror_image(image_array, 3)

    # empty filtered_image in the shape of the base image without the border padding
    filtered_image = image_array.copy()

    for x in range(rows):
        for y in range(cols):
            neighborhood_matrix = padded_corrupt_image[x: x+3, y: y+3]
            center_pixel_value = neighborhood_matrix[1, 1]

            # sorts the flattened array from least to greatest without affecting the original neighborhood_matrix
            sorted_window = np.sort(neighborhood_matrix.flatten())


            # this line here is getting the index values in the 1x9 array where the center pixel value is located
            # if more than one, looks like [2 7]
            center_pixel_positions = np.where(sorted_window == center_pixel_value)[0]
            first, last = center_pixel_positions[0], center_pixel_positions[-1]

            index = 0

            if first <= 4 <= last:
                continue
            elif last < 4:
                index = last
            else:
                index = first

            # index is to the right of median in acceptable range (left r-interval)
            if index >= len(sorted_window) - rank_value:
                avg_value = np.abs(int(sorted_window[index]) - int(sorted_window[index - 1]))
                if avg_value >= threshold_s:
                    filtered_image[x, y] = sorted_window[4]
            # index is to the left of median in acceptable range  (right r-interval)
            elif index <= rank_value - 1:
                avg_value = np.abs(int(sorted_window[index]) - int(sorted_window[index + 1]))
                if avg_value >= threshold_s:
                    filtered_image[x, y] = sorted_window[4]
            else:
                continue

    return filtered_image

def diff_rank_impulse_detector_filter_3x3Kernel_using_image(image_path, rank_value, threshold_s):
    """

    :param image_path: image path relative to this file
    :param rank_value: how many ranks from each end count as suspcious
    :param threshold_s: the minimum jump in intensity for a pixel to be determined as an impulse
    :return: an image filtered through differential rank impulse detection
    """
    image_2D = Image.open(image_path).convert('L')
    image_array = np.array(image_2D)


    rows, cols = image_array.shape
    padded_corrupt_image = mirror_image(image_array, 3)

    # empty filtered_image in the shape of the base image without the border padding
    filtered_image = image_array.copy()

    for x in range(rows):
        for y in range(cols):
            neighborhood_matrix = padded_corrupt_image[x: x+3, y: y+3]
            center_pixel_value = neighborhood_matrix[1, 1]

            # sorts the flattened array from least to greatest without affecting the original neighborhood_matrix
            sorted_window = np.sort(neighborhood_matrix.flatten())


            # this line here is getting the index values in the 1x9 array where the center pixel value is located
            # if more than one, looks like [2 7]
            center_pixel_positions = np.where(sorted_window == center_pixel_value)[0]
            first, last = center_pixel_positions[0], center_pixel_positions[-1]

            index = 0

            if first <= 4 <= last:
                continue
            elif last < 4:
                index = last
            else:
                index = first

            # index is to the right of median in acceptable range (left r-interval)
            if index >= len(sorted_window) - rank_value:
                avg_value = np.abs(int(sorted_window[index]) - int(sorted_window[index - 1]))
                if avg_value >= threshold_s:
                    filtered_image[x, y] = sorted_window[4]
            # index is to the left of median in acceptable range  (right r-interval)
            elif index <= rank_value - 1:
                avg_value = np.abs(int(sorted_window[index]) - int(sorted_window[index + 1]))
                if avg_value >= threshold_s:
                    filtered_image[x, y] = sorted_window[4]
            else:
                continue

    return filtered_image
# ================================================================================== #

# ========================= ER Median 3x3 ========================= #
def er_median_from_sorted_window(sorted_window, index, er_value):
    """
    Clamp system to make sure it doesn't access values that are out of bound when getting the er_window
    :param sorted_window: sorted window of the kernel
    :param index: index of the pixel of interest
    :param er_value: range value from pixel of interest
    :return: Returns the median value of the er_window
    """

    # Clamp system to make sure i don't access values that are out of bound
    start = np.clip(index - er_value, 0, 8)
    end = np.clip(index + er_value, 0, 8)
    er_list = sorted_window[start: end + 1]

    median_value = np.round(np.median(er_list))
    return median_value

def er_filtering_median_3x3Kernel_using_2DArray(image_array, er_value):
    """

    :param image_array: 2D numpy array of an image
    :param er_value: values in range of the interest pixel
    :return: an image filtered through er filtering (median)
    """

    er_value = np.clip(er_value, 1, 4)

    rows, cols = image_array.shape
    padded_corrupt_image = mirror_image(image_array, 3)

    # empty filtered_image in the shape of the base image without the border padding
    filtered_image = image_array.copy()

    for x in range(rows):
        for y in range(cols):
            neighborhood_matrix = padded_corrupt_image[x: x + 3, y: y + 3]
            center_pixel_value = neighborhood_matrix[1, 1]

            # sorts the flattened array from least to greatest without affecting the original neighborhood_matrix
            sorted_window = np.sort(neighborhood_matrix.flatten())

            center_pixel_positions = np.where(sorted_window == center_pixel_value)[0]
            first, last = center_pixel_positions[0], center_pixel_positions[-1]

            if first <= 4 <= last:
                continue
            elif last < 4:
                index = last
            else:
                index = first

            filtered_image[x, y] = er_median_from_sorted_window(sorted_window, index, er_value)

    return filtered_image

def er_filtering_median_3x3Kernel_using_image(image_path, er_value):
    image_2D = Image.open(image_path).convert('L')
    image_array = np.array(image_2D)

    return er_filtering_median_3x3Kernel_using_2DArray(image_array, er_value)
# ================================================================= #

# ========================== EV Mean 3x3 ========================== #
def ev_filtering_mean_3x3Kernel_using_2DArray(image_array, ev_value, adaptive=False):
    """

    :param adaptive: if True, ev = std of each pixel's 3x3 window
    :param image_array: 2D numpy array of an image
    :param ev_value: intensity tolerance value
    :return: an image filtered through ev filtering (mean)
    """

    rows, cols = image_array.shape
    padded_corrupt_image = mirror_image(image_array, 3)

    # empty filtered_image in the shape of the base image without the border padding
    filtered_image = image_array.copy()

    for x in range(rows):
        for y in range(cols):
            neighborhood_matrix = padded_corrupt_image[x : x+3, y : y+3]
            center_pixel_value = neighborhood_matrix[1, 1]

            # creates a flattened 1d array
            window = neighborhood_matrix.flatten()

            if adaptive:
                ev_value = get_std_of_image_array(neighborhood_matrix)

            ev_list = []
            for i in range(window.size):
                if (int(center_pixel_value) - ev_value) <= window[i] <= (int(center_pixel_value) + ev_value):
                    ev_list.append(window[i])

            ev_list_average = np.round(np.mean(ev_list))

            filtered_image[x, y] = ev_list_average

    return filtered_image

def ev_filtering_mean_3x3Kernel_using_image(image_path, ev_value, adapative):
    image_2D = Image.open(image_path).convert('L')
    image_array = np.array(image_2D)

    return ev_filtering_mean_3x3Kernel_using_2DArray(image_array, ev_value, adapative)
# ================================================================= #

# ========================== DRID ER 3x3 ========================== #
def drid_er_filter_3x3Kernel_using_2DArray(image_array, rank_value, threshold_s, er_value):
    """

    :param image_array: 2D numpy array of an image
    :param rank_value: how many ranks from each end count as suspcious
    :param threshold_s: the minimum jump in intensity for a pixel to be determined as an impulse
    :param er_value: range value from pixel of interest
    :return: an image filtered through differential rank impulse detection
    """
    rows, cols = image_array.shape
    padded_corrupt_image = mirror_image(image_array, 3)

    # empty filtered_image in the shape of the base image without the border padding
    filtered_image = image_array.copy()

    for x in range(rows):
        for y in range(cols):
            neighborhood_matrix = padded_corrupt_image[x: x+3, y: y+3]
            center_pixel_value = neighborhood_matrix[1, 1]

            # sorts the flattened array from least to greatest without affecting the original neighborhood_matrix
            sorted_window = np.sort(neighborhood_matrix.flatten())


            # this line here is getting the index values in the 1x9 array where the center pixel value is located
            # if more than one, looks like [2 7]
            center_pixel_positions = np.where(sorted_window == center_pixel_value)[0]
            first, last = center_pixel_positions[0], center_pixel_positions[-1]

            index = 0

            if first <= 4 <= last:
                continue
            elif last < 4:
                index = last
            else:
                index = first

            # index is to the right of median in acceptable range (left r-interval)
            if index >= len(sorted_window) - rank_value:
                avg_value = np.abs(int(sorted_window[index]) - int(sorted_window[index - 1]))
                if avg_value >= threshold_s:
                    filtered_image[x, y] = er_median_from_sorted_window(sorted_window, index, er_value)
            # index is to the left of median in acceptable range  (right r-interval)
            elif index <= rank_value - 1:
                avg_value = np.abs(int(sorted_window[index]) - int(sorted_window[index + 1]))
                if avg_value >= threshold_s:
                    filtered_image[x, y] = er_median_from_sorted_window(sorted_window, index, er_value)
            else:
                continue

    return filtered_image

def drid_er_filter_3x3Kernel_using_image(image_path, rank_value, threshold_s, er_value):
    image_2D = Image.open(image_path).convert('L')
    image_array = np.array(image_2D)

    return drid_er_filter_3x3Kernel_using_2DArray(image_array, rank_value, threshold_s, er_value)
# ================================================================= #


# ========== 3x3 convolution without normalizing (Laplacians, unsharp masking) ========== #
def convolve_3x3_no_normalizing(image_array, kernel):
    """

    :return: float 2D array, same size as image_array
    """
    rows, cols = image_array.shape
    padded_image = mirror_image(image_array, kernel=3).astype(float)
    filtered_image = np.zeros((rows, cols))

    for x in range(rows):
        for y in range(cols):
            neighborhood_matrix = padded_image[x: x + 3, y: y + 3]
            filtered_image[x, y] = np.sum(neighborhood_matrix * kernel)

    return filtered_image

def unsharp_masking_filter_3x3(image_array, k=1.5):
    unsharp_kernel = np.array([[-k / 9, -k / 9, -k / 9],
                               [-k / 9, k + 1 - k / 9, -k / 9],
                               [-k / 9, -k / 9, -k / 9]])

    return np.round(np.clip(convolve_3x3_no_normalizing(image_array, unsharp_kernel), 0, 255))

def laplace_One_filter(image_array):
    laplacian_1 = np.array([[0, 1, 0],
                                [1, -4, 1],
                                [0, 1, 0]], float)

    return np.clip(np.abs(convolve_3x3_no_normalizing(image_array, laplacian_1)), 0, 255)


def laplace_Two_filter(image_array):
    laplacian_2 = np.array([[1, 1, 1],
                            [1, -8, 1],
                            [1, 1, 1]], float)

    return np.clip(np.abs(convolve_3x3_no_normalizing(image_array, laplacian_2)), 0, 255)

def sobel_edge_filter(image_array):
    # measures change in the horizontal direction, meaning that it detects vertical edges
    horizontal_kernel = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])

    # measures change in the vertical direction, meaning that it detects horizontal edges
    vertical_kernel = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ])

    gx = convolve_3x3_no_normalizing(image_array, horizontal_kernel)
    gy = convolve_3x3_no_normalizing(image_array, vertical_kernel)

    magnitude = np.sqrt(gx**2 + gy**2)

    return np.clip(magnitude, 0, 255)

# ======= Frequency Domain Filters ======= #
def wiener_restore_channel(channel, psf, alpha):
    """
    Wiener restoration of one channel (gray image, R, G, B or Y), with K estimated from that channel.
    Used with apply_filter_to_RGB_image, so every channel gets its own noise estimate.
    """

    from FinalProject.wiener_restoration import estimate_noise_std, wiener_filter

    sigma_noise = estimate_noise_std(channel)
    k = sigma_noise**2 / np.var(channel.astype(float))
    return wiener_filter(channel, psf, alpha, k)