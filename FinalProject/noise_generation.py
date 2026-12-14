from FinalProject.image_stats import statistics_of_image_from_file, statistics_of_image_from_image_array
import numpy as np
from PIL import Image


def create_image_noise_field_from_image(image_file, coefficient):

    # image_file in 2D array of intensities
    image_2D = Image.open(image_file).convert('L')  # .convert('L') here specifically forces grayscale on load
    image_2D_Array = np.array(image_2D)

    # ============ Noise Field Creation ============== #
    # Gets the amount of rows and columns in this form (rows, col)
    dimensions = image_2D_Array.shape

    imageStats = statistics_of_image_from_file(image_file)
    image_STD = imageStats["STD"]

    noise_STD = coefficient * image_STD

    # This will create a 2D array in the same shape of the image with random gaussian values with a mean of 0
    # loc represents the desired mean
    # scale is the desired standard deviation
    # size is the size of the 2d array (copied to be the same dimensions as the given image)
    noise_field = np.random.normal(loc = 0, scale = noise_STD, size = dimensions)
    # ================================================ #

    return noise_field

def create_image_noise_field_from_image_array(image_array, coefficient):
    # ============ Noise Field Creation ============== #
    # Gets the amount of rows and columns in this form (rows, col)
    dimensions = image_array.shape

    imageStats = statistics_of_image_from_image_array(image_array)
    image_STD = imageStats["STD"]

    noise_STD = coefficient * image_STD

    # This will create a 2D array in the same shape of the image with random gaussian values with a mean of 0
    # loc represents the desired mean
    # scale is the desired standard deviation
    # size is the size of the 2d array (copied to be the same dimensions as the given image)
    noise_field = np.random.normal(loc=0, scale=noise_STD, size=dimensions)
    # ================================================ #

    return noise_field


# ========================= Gaussian Noise ========================= #
def add_gaussian_noise_to_image(image_file, coefficient):
    """

    :param image_file: path of image file relative to this file
    :param coefficient: coefficient of gaussian noise
    :return:
    """
    # image_file in 2D array of intensities
    image_2D = Image.open(image_file).convert('L')
    image_2D_Array = np.array(image_2D)

    noise_field = create_image_noise_field_from_image(image_file, coefficient)

    # As these are both numpy arrays, I am able to use this shortcut to just add the two arrays
    # granted, this works only because they are of the same size
    noisy_image = image_2D_Array + noise_field

    noisy_image = np.clip(noisy_image, 0, 255)
    noisy_image = noisy_image.astype(np.uint8)

    return noisy_image

def add_gaussian_noise_to_image_array(image_array, coefficient):
    """

    :param image_array: 2d numpy image array
    :param coefficient: coefficient of gaussian noise
    :return:
    """
    # image_file in 2D array of intensities

    noise_field = create_image_noise_field_from_image_array(image_array, coefficient)

    # As these are both numpy arrays, I am able to use this shortcut to just add the two arrays
    # granted, this works only because they are of the same size
    noisy_image = image_array + noise_field

    noisy_image = np.clip(noisy_image, 0, 255)
    noisy_image = noisy_image.astype(np.uint8)

    return noisy_image

        # === Frequency Domain === #

        # === Frequency Domain === #
def add_gaussian_blur_PSD_to_image_array(image_array):
    print("Hello")

def add_gaussian_blur_PSD_to_image(image_path):
    image_2D = Image.open(image_path).convert('L')  # .convert('L') here specifically forces grayscale on load
    image_2D_Array = np.array(image_2D)

    return add_gaussian_blur_PSD_to_image_array(image_2D_Array)

# ================================================================== #

# ========================= Impulse Noise ========================= #
def apply_impulse_noise_1D_array(image_array, corruption_percent):
    """
    When calling this function, enter corruption_percent as a float value ranging from 0 to 1

    :param image_array: numpy array of the image
    :param corruption_percent: Float value ranging from 0-1 representing the corruption percentage
    :return: A 1D numpy array representing the image_array after undergoing impulse noise corruption
    """
    # Creating a copy of the image_array to work with
    image_array_copy = np.copy(image_array)

    for i in range (len(image_array_copy)):
        percent = np.random.random()
        if percent < corruption_percent:
            # random number from [0, 256)
            image_array_copy[i] = np.random.randint(0, 256)

    return image_array_copy

def apply_impulse_noise_2D_array(image_array, corruption_percent):
    """
    When calling this function, enter corruption_percent as a float value ranging from 0 to 1

    :param image_array: numpy 2d array of the image
    :param corruption_percent: Float value ranging from 0-1 representing the corruption percentage
    :return: A 2D numpy array representing the image_array after undergoing impulse noise corruption
    """
    # Creating a copy of the image_array to work with
    image_array_copy = np.copy(image_array)

    rows, cols = image_array_copy.shape
    for x in range (rows):
        for y in range (cols):
            percent = np.random.random()
            if percent < corruption_percent:
                # random number from [0, 256)
                image_array_copy[x, y] = np.random.randint(0, 256)

    return image_array_copy

def apply_impulse_noise_image_path(image_path, corruption_percent):
    """

    :param image_path: path of the image you want in relation to this file
    :param corruption_percent: Float value ranging from 0-1 representing the corruption percentage
    :return: A 2D numpy array representing the image_array after undergoing impulse noise corruption
    """

    image_2D = Image.open(image_path).convert('L')
    image_2D_numpy = np.array(image_2D)

    return apply_impulse_noise_2D_array(image_2D_numpy, corruption_percent)
# ================================================================= #

# ========================= Salt/Pepper Noise ========================= #
def apply_salt_and_pepper_impulse_noise_1D_array(image_array, corruption_percent):
    """
    When calling this function, enter corruption_percent as a float value ranging from 0 to 1

    :param image_array: numpy array of the image
    :param corruption_percent: Float value ranging from 0-1 representing the corruption percentage
    :return: A 1D numpy array representing the image_array after undergoing salt and pepper impulse noise corruption
    """
    # Creating a copy of the image_array to work with
    image_array_copy = np.copy(image_array)

    for i in range (len(image_array_copy)):
        percent = np.random.random()

        # if percent is under corruption_percent /  2 pixel intensity turns into 0
        if percent < corruption_percent / 2:
            image_array_copy[i] = 0
        # if percent is under corruption_percent /  2 pixel intensity turns into 255
        elif percent < corruption_percent:
            image_array_copy[i] = 255


    return image_array_copy

def apply_salt_and_pepper_impulse_noise_2D_array(image_array, corruption_percent):
    """
    When calling this function, enter corruption_percent as a float value ranging from 0 to 1

    :param image_array: numpy 2d array of the image
    :param corruption_percent: Float value ranging from 0-1 representing the corruption percentage
    :return: A 2D numpy array representing the image_array after undergoing salt and pepper impulse noise corruption
    """
    # Creating a copy of the image_array to work with
    image_array_copy = np.copy(image_array)

    rows, cols = image_array_copy.shape
    for x in range(rows):
        for y in range(cols):
            percent = np.random.random()

            # if percent is under corruption_percent /  2 pixel intensity turns into 0
            if percent < corruption_percent / 2:
                image_array_copy[x, y] = 0
            # if percent is under corruption_percent /  2 pixel intensity turns into 255
            elif percent < corruption_percent:
                image_array_copy[x, y] = 255


    return image_array_copy

def apply_salt_and_pepper_impulse_noise_image_path(image_path, corruption_percent):
    """

    :param image_path: numpy 2d array of the image
    :param corruption_percent: Float value ranging from 0-1 representing the corruption percentage
    :return: A 2D numpy array representing the image_array after undergoing salt and pepper impulse noise corruption
    """

    image_2D = Image.open(image_path).convert('L')
    image_2D_numpy = np.array(image_2D)

    # Can uncomment this section if you want to see how many pixels were changed from the original image
    # noisy = apply_salt_and_pepper_impulse_noise_2D_array(image_2D_numpy, corruption_percent)
    # changed = np.count_nonzero(noisy != image_2D_numpy)
    # print(changed)
    # return noisy

    return apply_salt_and_pepper_impulse_noise_2D_array(image_2D_numpy, corruption_percent)
# ===================================================================== #


