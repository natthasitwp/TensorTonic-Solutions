from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    # Write code here
    mean = np.mean(x)
    median = np.median(x)
    cnt = Counter(x)
    max_count = max(cnt.values())
    mode = min(value for value, count in cnt.items() if count == max_count)
    
    return {"mean":float(mean) , "median":float(median), "mode":float(mode)}