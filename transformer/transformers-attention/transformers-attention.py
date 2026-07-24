import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Compute scaled dot-product attention.
    """
    # Your code here
    S = Q @ K.transpose(-2, -1)
    S_scaled = S / math.sqrt(K.shape[-1])
    W = F.softmax(S_scaled,dim=-1)
    O = W @ V
    return O