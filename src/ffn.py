import numpy as np

def relu(x):

    return np.maximum(0, x)


def ffn(x):

    d_model = x.shape[-1]
    d_ff = 2048

    W1 = np.random.randn(d_model, d_ff)
    W2 = np.random.randn(d_ff, d_model)

    return relu(x @ W1) @ W2