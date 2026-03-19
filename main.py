import numpy as np

from src.attention import scaled_dot_product_attention
from src.ffn import ffn
from src.add_norm import add_norm
from src.encoder import EncoderBlock

batch = 1
seq = 5
d_model = 512

X = np.random.randn(batch, seq, d_model)

Q = X
K = X
V = X

att = scaled_dot_product_attention(Q, K, V)

out1 = add_norm(X, att)

out2 = ffn(out1)

out3 = add_norm(out1, out2)

print(out3.shape)


batch = 1
seq = 5
d_model = 512

X = np.random.randn(batch, seq, d_model)

encoder = EncoderBlock(d_model)

Z = encoder.forward(X)

print(Z.shape)