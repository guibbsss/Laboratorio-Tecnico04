import numpy as np

from src.attention import scaled_dot_product_attention
from src.ffn import ffn
from src.add_norm import add_norm
from src.mask import create_causal_mask


class DecoderBlock:

    def __init__(self, d_model):

        self.d_model = d_model

        self.WQ1 = np.random.randn(d_model, d_model)
        self.WK1 = np.random.randn(d_model, d_model)
        self.WV1 = np.random.randn(d_model, d_model)

        self.WQ2 = np.random.randn(d_model, d_model)
        self.WK2 = np.random.randn(d_model, d_model)
        self.WV2 = np.random.randn(d_model, d_model)


    def forward(self, y, Z):

        seq_len = y.shape[1]

        mask = create_causal_mask(seq_len)

        Q1 = y @ self.WQ1
        K1 = y @ self.WK1
        V1 = y @ self.WV1

        att1 = scaled_dot_product_attention(Q1, K1, V1, mask)

        out1 = add_norm(y, att1)

        Q2 = out1 @ self.WQ2
        K2 = Z @ self.WK2
        V2 = Z @ self.WV2

        att2 = scaled_dot_product_attention(Q2, K2, V2)

        out2 = add_norm(out1, att2)

        out3 = ffn(out2)

        out4 = add_norm(out2, out3)

        return out4