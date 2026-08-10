import numpy as np

def identity_block(x, W1, W2):
    """
    Returns: np.ndarray of shape (batch, channels) with identity residual block output
    """
    W1 = np.array(W1)
    W2 = np.array(W2)
    h = np.maximum(x @ W1.T,0)
    h_projected = h @ W2.T
    y = np.maximum(h_projected + x,0)
    return y
