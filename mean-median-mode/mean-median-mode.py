from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    # Write code here
    arr = np.asarray(x, dtype=float)
    values, counts = np.unique(arr, return_counts=True)

    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "mode": float(values[np.argmax(counts)]),
    }