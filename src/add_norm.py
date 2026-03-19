import numpy as np

def layer_norm(x):

    mean = np.mean(x, axis=-1, keepdims=True)
    std = np.std(x, axis=-1, keepdims=True)

    return (x - mean) / (std + 1e-6)


def add_norm(x, sublayer):

    return layer_norm(x + sublayer)