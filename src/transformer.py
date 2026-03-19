import numpy as np

from src.encoder import EncoderBlock
from src.decoder import DecoderBlock


class Transformer:

    def __init__(self, d_model):

        self.encoder = EncoderBlock(d_model)
        self.decoder = DecoderBlock(d_model)


    def forward(self, encoder_input, decoder_input):

        Z = self.encoder.forward(encoder_input)

        output = self.decoder.forward(decoder_input, Z)

        return output