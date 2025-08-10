import torch
# from torchtext.vocab import build_vocab_from_iterator, Vocab
# from torch.utils.data import Dataset, DataLoader
# from nltk.tokenize import word_tokenize
# import re
# from tqdm import tqdm
# import numpy as np
# import matplotlib.pyplot as plt
from utils import positionalencoding,nhead,device,dmodel,nlayers,vectorlen,MHA,selfattention,FeedForward,CrossAttention,crossattentionhead,maxoutputlen,maxiters
from copy import copy

class DecoderBlock(torch.nn.Module):
    def __init__(self):
        super(DecoderBlock,self).__init__()
        self.mhablock = MHA()
        self.crossattention = CrossAttention()
        self.feedforward = FeedForward()
        self.norm = torch.nn.LayerNorm(dmodel,device=device)
    def forward(self,x,encoderout,iternum:torch.Tensor|None=None):
        x = self.norm(x + self.mhablock(x,iternum))
        x = self.norm(x + self.crossattention(x,encoderout))
        x = self.norm(x + self.feedforward(x))
        return x
        
class Decoder(torch.nn.Module):
    def __init__(self,vocablen,start_token,end_token):
        super(Decoder,self).__init__()
        self.vocablen = vocablen
        self.decoderblocks = [DecoderBlock() for _ in range(nlayers)]
        self.fc = torch.nn.Linear(dmodel,self.vocablen,device=device)
        self.pe = positionalencoding()
        self.embeddinglayer = torch.nn.Embedding(self.vocablen,dmodel,device=device)
        self.start_token = start_token
        self.end_token = end_token
        
    def forward(self, encoderout,inputs:torch.Tensor | None=None):
        if inputs != None:
            seqlen = inputs.size(-1)
            vectorinput = self.embeddinglayer(inputs)
            vectorinput += self.pe(vectorinput)
            answers = []
            for iternum in range(seqlen):
                curinput = vectorinput
                for decoder in self.decoderblocks:
                    curinput = decoder(curinput,encoderout,iternum)
                answers.append(curinput[:,iternum])
            out = self.fc(torch.stack(answers))
            return out
        
        else:
            curbatch_size = len(encoderout)
            inputs = torch.tensor([[self.start_token] for _ in range(curbatch_size)],device=device)
            outputs = []
            sentend = [0 for _ in range(curbatch_size)]
            iternum = 0
            numcomplete = 0
            while(iternum<maxiters):
                seqlen = len(inputs[0])
                vectorinput = self.embeddinglayer(inputs)
                vectorinput += self.pe(vectorinput)
                out = decoder(vectorinput,encoderout)
                new_word_probabilities = self.fc(out[:,-1])
                outputs.append(new_word_probabilities)
                predictions = torch.argmax(new_word_probabilities,dim=1)
                for num in curbatch_size:
                    if(sentend[num]==0 and int(predictions[num]) == self.end_token):
                        numcomplete+=1
                        sentend[num]=1
                if numcomplete == curbatch_size:
                    return torch.stack(outputs)
                
                inputs = torch.cat((inputs,predictions.unsqueeze(1)),dim=-1)
            return torch.stack(outputs)