import numpy as np

def softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray,
                         W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray,
                         W_o: np.ndarray, num_heads: int) -> np.ndarray:
    """
    Multi-head attention.
    """
    # Your code here
    d_model = Q.shape[-1]
    d_k = d_model // num_heads
    
    # Project K Q V
    q_proj = Q @ W_q
    k_proj = K @ W_k
    v_proj = V @ W_v

    # Reshape to heads, group heads
    q_head = q_proj.reshape(q_proj.shape[0], q_proj.shape[1], num_heads,d_k).transpose(0,2,1,3)
    k_head = k_proj.reshape(k_proj.shape[0], k_proj.shape[1], num_heads,d_k).transpose(0,2,1,3)
    v_head = v_proj.reshape(v_proj.shape[0], v_proj.shape[1], num_heads,d_k).transpose(0,2,1,3)

    # Compute attention score
    score = softmax((q_head @ k_head.mT) / np.sqrt(d_k))
    context = score @ v_head

    return context.transpose(0,2,1,3).reshape(q_proj.shape[0], q_proj.shape[1], num_heads*d_k) @ W_o
    