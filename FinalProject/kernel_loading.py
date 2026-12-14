import numpy as np


def parse_kernel_weight(token):
    """
    Converts one kernel weight from text into a float.
    Accepts normal numbers ("2", "-0.5") and fractions ("1/16").
    """
    if "/" in token:
        numerator, denominator = token.split("/")
        return float(numerator) / float(denominator)
    return float(token)


def parse_kernel_from_text(text):
    """
    Builds a 3x3 kernel from text, what a user typed in the GUI or the contents of a file.

    The 9 weights can be separated by spaces, commas, semicolons or new lines, so all of these work:
        "1 2 1 2 4 2 1 2 1"
        "1, 2, 1; 2, 4, 2; 1, 2, 1"
        1 2 1
        2 4 2
        1 2 1
    Lines starting with # are ignored (comments in a kernel file).

    :param text: string containing the 9 kernel weights, row by row
    :return: 3x3 numpy float array
    """
    lines = [line for line in text.splitlines() if not line.strip().startswith("#")]
    cleaned = " ".join(lines).replace(",", " ").replace(";", " ")
    tokens = cleaned.split()

    if len(tokens) != 9:
        raise ValueError(f"A 3x3 kernel needs exactly 9 weights, but {len(tokens)} were given.")

    try:
        weights = [parse_kernel_weight(token) for token in tokens]
    except (ValueError, ZeroDivisionError):
        raise ValueError("Every kernel weight must be a number or a fraction like 1/16.")

    return np.array(weights, dtype=float).reshape(3, 3)


def load_kernel_from_file(file_path):
    """
    Loads a 3x3 kernel from a text file (same formats as parse_kernel_from_text).

    :param file_path: path to the .txt file
    :return: 3x3 numpy float array
    """
    with open(file_path, "r") as file:
        return parse_kernel_from_text(file.read())
