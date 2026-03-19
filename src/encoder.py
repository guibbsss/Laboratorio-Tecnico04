import numpy as np

from src.attention import scaled_dot_product_attention
from src.ffn import ffn
from src.add_norm import add_norm


class EncoderBlock:

    def __init__(self, d_model):

        self.d_model = d_model

        self.WQ = np.random.randn(d_model, d_model)
        self.WK = np.random.randn(d_model, d_model)
        self.WV = np.random.randn(d_model, d_model)


    def forward(self, x):

        Q = x @ self.WQ
        K = x @ self.WK
        V = x @ self.WV

        att = scaled_dot_product_attention(Q, K, V)

        out1 = add_norm(x, att)

        out2 = ffn(out1)

        out3 = add_norm(out1, out2)

        return out3