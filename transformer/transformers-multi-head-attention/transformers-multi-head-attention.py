import numpy as np

def softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray,
                         W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray,
                         W_o: np.ndarray, num_heads: int) -> np.ndarray:
    """
    Compute multi-head attention.
    """
    # Your code here
    d_model= V.shape[-1]
    d_head = d_model // num_heads
    k_shape = K.shape
    q_shape = Q.shape
    v_shape = V.shape

    # Project K, Q, V
    q_proj = Q @ W_q
    k_proj = K @ W_k
    v_proj = V @ W_v

    # Seperate heads
    q = q_proj.reshape((q_shape[0],q_shape[1],num_heads,d_head))
    k = k_proj.reshape((k_shape[0],k_shape[1],num_heads,d_head))
    v = v_proj.reshape((v_shape[0],v_shape[1],num_heads,d_head))
    
    # Group heads
    q = q.transpose(0,2,1,3)
    k = k.transpose(0,2,1,3)
    v = v.transpose(0,2,1,3)

    # Compute Attention
    context = softmax((q @ k.mT) / np.sqrt(d_head)) @ v

    # Concat
    context = context.transpose(0,2,1,3)

    # Regroup 
    context = context.reshape((q_shape[0],q_shape[1],num_heads*d_head))
    return context @ W_o
    
    