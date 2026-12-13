from PIL import Image
import numpy as np
from scipy.stats import chi2


def generate_histogram(image_path):
    """Count RGB channel intensities from 0 to 255."""
    with Image.open(image_path) as img:
        rgb_array = np.array(img.convert("RGB"))
    return np.bincount(rgb_array.flatten(), minlength=256)


def chi_square_test(histogram):
    """Compare even-odd intensity pairs using an existing histogram."""
    chi_square = 0.0
    valid_pairs = 0

    for i in range(0, 256, 2):
        even_count = histogram[i]
        odd_count = histogram[i + 1]
        expected = (even_count + odd_count) / 2

        if expected >= 5:
            chi_square += (even_count - expected) ** 2 / expected
            chi_square += (odd_count - expected) ** 2 / expected
            valid_pairs += 1

    if valid_pairs == 0:
        raise ValueError("Not enough valid intensity pairs")

    p_value = chi2.sf(chi_square, valid_pairs)
    return chi_square, p_value


def pixel_difference(original_path, stego_path):
    """Return absolute RGB differences using signed integers."""
    with Image.open(original_path) as img:
        original = np.array(img.convert("RGB"), dtype=np.int16)
    with Image.open(stego_path) as img:
        stego = np.array(img.convert("RGB"), dtype=np.int16)

    if original.shape != stego.shape:
        raise ValueError("Image dimensions do not match")
    return np.abs(original - stego)


def measure_distortion(original_path, stego_path):
    difference = pixel_difference(original_path, stego_path)
    modified_channels = np.count_nonzero(difference)
    modified_percentage = modified_channels / difference.size * 100
    maximum_difference = np.max(difference)
    return modified_channels, modified_percentage, maximum_difference
