import numpy as np

def softmax(x):

    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))

    return exp / np.sum(exp, axis=-1, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):

    d_k = Q.shape[-1]

    scores = Q @ K.transpose(0,2,1)

    scores = scores / np.sqrt(d_k)

    if mask is not None:
        scores = scores + mask

    attention = softmax(scores)

    output = attention @ V

    return output