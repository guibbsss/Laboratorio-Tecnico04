import numpy as np

from src.attention import scaled_dot_product_attention
from src.ffn import ffn
from src.add_norm import add_norm
from src.encoder import EncoderBlock
from src.decoder import DecoderBlock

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

batch = 1
seq_enc = 5
seq_dec = 4
d_model = 512

encoder_output = np.random.randn(batch, seq_enc, d_model)
decoder_input = np.random.randn(batch, seq_dec, d_model)

decoder = DecoderBlock(d_model)

output = decoder.forward(decoder_input, encoder_output)

print(output.shape)


import numpy as np

from src.transformer import Transformer


d_model = 512

model = Transformer(d_model)

encoder_input = np.random.randn(1, 2, d_model)

vocab = ["<START>", "Thinking", "Machines", "are", "cool", "<EOS>"]

sequence = ["<START>"]

while True:

    decoder_input = np.random.randn(1, len(sequence), d_model)

    output = model.forward(encoder_input, decoder_input)

    logits = np.random.randn(len(vocab))

    probs = np.exp(logits) / np.sum(np.exp(logits))

    next_index = np.argmax(probs)

    next_token = vocab[next_index]

    sequence.append(next_token)

    if next_token == "<EOS>" or len(sequence) > 10:
        break

print(sequence)