import math
import numpy as np
from PIL import Image

def statistics_of_image_from_file(image_file):
    returnDictInfo = {
        "ImageFileName": image_file,
        "Image Shape": [],
        "Flattened Image": [],
        "PixelCount": 0.0,
        "Min": 0.0,
        "Max": 0.0,
        "Mean": 0.0,
        "STD": 0.0,
        "Variance": 0.0,
        "SNR": 0.0,
        "Histogram": {0: 0},
        "Probabilities": {0, 0},
        "Image2D": []
    }

    # initializes a dictionary of intensities for use, setting up histogram basically
    intensityDict = {i: 0 for i in range(256)}

    # Original Grayscale Image in 2D array of intensities
    image2D = Image.open(image_file).convert('L')  # .convert('L') here specifically forces grayscale on load
    returnDictInfo["Image2D"] = image2D
    image2D_array = np.array(image2D)
    returnDictInfo["Image Shape"] = image2D_array.shape # This is just returning something like (512, 512) literally just the rows and columns amount for the 2D array, this will be useful for later

    # Original Grayscale image in 1D array of intensities
    flattenedImage = image2D_array.flatten() # This will flatten the image into a 1D array of intensities. Specifically rows and col

    returnDictInfo["Flattened Image"] = flattenedImage
    returnDictInfo["PixelCount"] = len(flattenedImage)

    # ==========================

    # This loop will fill out the dictionary, if there are 2532 pixels with the intensity 4, flattenedImage[4] = 2532
    # flattenedImage[i] does give an issue here because it's an array of tuples, but since the intensities are all ints
    # in nature (HAVE to be whole numbers) it doesn't lead to an error
    for i in range (len(flattenedImage)):
        intensityDict[flattenedImage[i]] += 1

    returnDictInfo["Histogram"] = intensityDict
    returnDictInfo["Min"] = min_of_histogram(intensityDict)
    returnDictInfo["Max"] = max_of_histogram(intensityDict)

    # ==========================
    probabilityDict = get_intensity_probabilities_dict(intensityDict, returnDictInfo["PixelCount"])

    returnDictInfo["Probabilities"] = probabilityDict

    returnDictInfo["Mean"] = get_mean_of_histogram(probabilityDict)
    # ==========================

    returnDictInfo["Variance"] = get_variance_of_histogram(returnDictInfo["Mean"], probabilityDict)
    returnDictInfo["STD"] = get_std_from_variance(returnDictInfo["Variance"])

    # ==========================
    returnDictInfo["SNR"] = get_SNR_from_mean_and_std(returnDictInfo["Mean"], returnDictInfo["STD"])
    # ==========================

    image_2D = returnDictInfo["Flattened Image"].reshape(returnDictInfo["Image Shape"])
    returnDictInfo["Image2D"] = image_2D

    # ==========================
    return returnDictInfo

def statistics_of_image_from_image_array(image_array):
    returnDictInfo = {
        "ImageFileName": None,
        "Image Shape": [],
        "Flattened Image": [],
        "PixelCount": 0.0,
        "Min": 0.0,
        "Max": 0.0,
        "Mean": 0.0,
        "STD": 0.0,
        "Variance": 0.0,
        "SNR": 0.0,
        "Histogram": {0: 0},
        "Probabilities": {0, 0},
        "Image2D": []
    }

    # initializes a dictionary of intensities for use, setting up histogram basically
    intensityDict = {i: 0 for i in range(256)}

    # Original Grayscale Image in 2D array of intensities
    returnDictInfo["Image2D"] = image_array
    image2D_array = np.array(image_array)
    returnDictInfo[
        "Image Shape"] = image2D_array.shape  # This is just returning something like (512, 512) literally just the rows and columns amount for the 2D array, this will be useful for later

    # Original Grayscale image in 1D array of intensities
    flattenedImage = image2D_array.flatten()  # This will flatten the image into a 1D array of intensities. Specifically rows and col

    returnDictInfo["Flattened Image"] = flattenedImage
    returnDictInfo["PixelCount"] = len(flattenedImage)

    # ==========================

    # This loop will fill out the dictionary, if there are 2532 pixels with the intensity 4, flattenedImage[4] = 2532
    # flattenedImage[i] does give an issue here because it's an array of tuples, but since the intensities are all ints
    # in nature (HAVE to be whole numbers) it doesn't lead to an error
    for i in range(len(flattenedImage)):
        intensityDict[flattenedImage[i]] += 1

    returnDictInfo["Histogram"] = intensityDict
    returnDictInfo["Min"] = min_of_histogram(intensityDict)
    returnDictInfo["Max"] = max_of_histogram(intensityDict)

    # ==========================
    probabilityDict = get_intensity_probabilities_dict(intensityDict, returnDictInfo["PixelCount"])

    returnDictInfo["Probabilities"] = probabilityDict

    returnDictInfo["Mean"] = get_mean_of_histogram(probabilityDict)
    # ==========================

    returnDictInfo["Variance"] = get_variance_of_histogram(returnDictInfo["Mean"], probabilityDict)
    returnDictInfo["STD"] = get_std_from_variance(returnDictInfo["Variance"])

    # ==========================
    returnDictInfo["SNR"] = get_SNR_from_mean_and_std(returnDictInfo["Mean"], returnDictInfo["STD"])
    # ==========================

    image_2D = returnDictInfo["Flattened Image"].reshape(returnDictInfo["Image Shape"])
    returnDictInfo["Image2D"] = image_2D

    # ==========================
    return returnDictInfo

def get_intensity_probabilities_dict(intensity_dict, pixel_count):
    """

    :param intensity_dict: his parameter should be the histogram itself of the image
    :param pixel_count: the amount of pixels in the image itself
    :return: This returns a dictionary containing the probabilities of every intensity in the image
    """
    probability_dict = intensity_dict.copy()
    for i in range(len(intensity_dict)):
        probability_dict[i] /= pixel_count

    return probability_dict

# - - - - - -
def get_mean_of_histogram(probability_dict):
    """

    :param probability_dict: This should be the probability dictionary for the intensities in the image
    :return: This will return the mean of the histogram (Statistical Version instead of the Sampling Version)
    """
    mean = 0
    for i in range (len(probability_dict)):
        mean += (i * probability_dict[i])

    return mean

# - - - - - -
def get_variance_of_histogram(mean, probability_dict):
    """

    :param mean: This should be the mean of the histogram, a direct number (float)
    :param probability_dict: This should be the probability dictionary for the intensities in the image
    :return: Returns the variance of the histogram (Statistically Correct Definition)
    """
    variance = 0
    for i in range(len(probability_dict)):
        sum = math.pow((i - mean), 2) * probability_dict[i]
        variance += sum

    return variance
# - - - - - -
def get_std_from_variance(variance):
    """

    :param variance: This should be the variance of the histogram (Specifically gotten from the Statistically correct definition)
    :return: Returns the standard deviation of the image
    """
    return math.sqrt(variance)

# - - - - - -
def get_SNR_from_mean_and_std(mean, std):
    return mean / std

def get_mean_and_std_of_image_array(image_array):
    """

    :param image_array: a numpy array of pixel intensities (2D or already flattened)
    :return: (mean, std) as a tuple of floats
    """
    flattened_image = image_array.flatten()
    pixel_count = len(flattened_image)

    intensity_dict = {i: 0 for i in range(256)}
    for i in range(pixel_count):
        intensity_dict[flattened_image[i]] += 1

    probability_dict = get_intensity_probabilities_dict(intensity_dict, pixel_count)

    mean = get_mean_of_histogram(probability_dict)
    variance = get_variance_of_histogram(mean, probability_dict)
    std = get_std_from_variance(variance)

    return mean, std


def get_mean_of_image_array(image_array):
    mean, std = get_mean_and_std_of_image_array(image_array)
    return mean

def get_std_of_image_array(image_array):
    mean, std = get_mean_and_std_of_image_array(image_array)
    return std

def get_mean_of_image_path(image_path):
    image_array = np.array(Image.open(image_path).convert('L'))
    return get_mean_of_image_array(image_array)


def get_std_of_image_path(image_path):
    image_array = np.array(Image.open(image_path).convert('L'))
    return get_std_of_image_array(image_array)

# - - - - -
def min_of_histogram(intensity_dict):
    """

    :param intensity_dict: intensity_dict: This parameter should be the histogram itself of the image
    :return: This returns the min, or lowest intensity in the image
    """
    min = 255
    # Keeping this for now, in future since the intensities are already ordered I could
    # stop the loop at the first intensities that shows up more than 0 times
    for i in range(len(intensity_dict)):
        if intensity_dict[i] != 0 and i < min:
            min = i

    return min
# - - - - -
def max_of_histogram(intensity_dict):
    """

    :param intensity_dict: This parameter should be the histogram itself of the image
    :return: This returns the max, or highest intensity in the image
    """
    max = 0
    for i in range(len(intensity_dict)):
        if intensity_dict[i] != 0 and i > max:
            # print("Max", i)
            max = i

    return max

# ========================= MSE / RMSE / PSNR ========================= #
def convert_image_to_2d_numpy_array(image_file):
    image_file_2D = Image.open(image_file).convert('L')  # .convert('L') here specifically forces grayscale on load
    image_file_np_array = np.array(image_file_2D).astype(float)  # converting to float so that numbers don't get wrapped around the 8 bit limit of the current datatype(uint8)

    return image_file_np_array

# ====== Get MSE Functions ====== #
def get_MSE_between_two_images(image_File_One, image_File_Two):
    array_one = convert_image_to_2d_numpy_array(image_File_One)
    array_two = convert_image_to_2d_numpy_array(image_File_Two)
    return get_MSE_between_two_arrays(array_one, array_two)

def get_MSE_between_two_arrays(array_one, array_two):
    """
    Both Arrays must be numpy arrays
    Both arrays must be the same shape.
    :param array_one: The first Array
    :param array_two: The second Array
    :return: the MSE between two arrays
    """
    array_one_flat = array_one.astype(float).flatten()
    array_two_flat = array_two.astype(float).flatten()

    dimensions = array_one.shape

    # =============== Building MSE Value ============== #
    mse_value = 0
    for i in range(len(array_one_flat)):
        mse_value += math.pow((array_one_flat[i] - array_two_flat[i]), 2)

    mse_value *= (1 / array_one.size)
    # ================================================= #

    return mse_value
# =============================== #

# ====== Get RMSE Functions ====== #
def get_RMSE_between_two_images(image_File_One, image_File_Two):
    return math.sqrt(get_MSE_between_two_images(image_File_One, image_File_Two))

def get_RMSE_between_two_arrays(array_one, array_two):
    return math.sqrt(get_MSE_between_two_arrays(array_one, array_two))
# ================================ #

# ====== Get PSNR Functions ====== #
def get_PSNR_between_two_images(image_File_One, image_File_Two):
    RMSE = get_RMSE_between_two_images(image_File_One, image_File_Two)
    PSNR = 20 * math.log( (255 / RMSE) , 10)
    return PSNR

def get_PSNR_between_two_arrays(array_one, array_two):
    RMSE = get_RMSE_between_two_arrays(array_one, array_two)
    PSNR = 20 * math.log((255 / RMSE), 10)
    return PSNR
# ================================ #
