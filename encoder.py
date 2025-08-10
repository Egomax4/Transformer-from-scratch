import torch
# from torchtext.vocab import build_vocab_from_iterator, Vocab
# from torch.utils.data import Dataset, DataLoader
# from nltk.tokenize import word_tokenize
# import re
# from tqdm import tqdm
# import numpy as np
# import matplotlib.pyplot as plt
from utils import positionalencoding,nhead,device,dmodel,nlayers,vectorlen,MHA,selfattention,FeedForward

class EncoderBlock(torch.nn.Module):
    def __init__(self):
        super(EncoderBlock,self).__init__()
        self.mhablock = MHA()
        self.feedforward = FeedForward()
        self.norm = torch.nn.LayerNorm(dmodel,device=device)
    def forward(self,x):
        x = self.norm(x + self.mhablock(x))
        x = self.norm(x + self.feedforward(x))
        return x
        
class Encoder(torch.nn.Module):
    def __init__(self,vocablen):
        super(Encoder,self).__init__()
        self.vocablen = vocablen
        self.encoderblocks = [EncoderBlock() for _ in range(nlayers)]
        self.pe = positionalencoding()
        self.embeddinglayer = torch.nn.Embedding(self.vocablen,dmodel,device=device)
        
    def forward(self,inputs):
        vectorinput = self.embeddinglayer(inputs)
        vectorinput += self.pe(vectorinput)
        for encoder_layer in self.encoderblocks:
            vectorinput = encoder_layer(vectorinput)
        return vectorinput