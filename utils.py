import torch
from torchtext.vocab import build_vocab_from_iterator, Vocab
from torch.utils.data import Dataset, DataLoader
import gensim.downloader as api
from nltk.tokenize import word_tokenize
import re
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
START_TOKEN = "<s>"
END_TOKEN = "</s>"
UNKNOWN_TOKEN = "<unk>"
PAD_TOKEN = "<pad>"
max_len = 1000
dmodel = 256
nhead = 4
nlayers = 2

dmodel2 = 100
nhead2 = 4
nlayer2 = 4

dmodel3 = 500
nhead3 = 1
nlayers3 = 1

vectorlen = 100
dk = 100
dv = dk
ffnn_hidden_dim = 100
maxoutputlen = 120
batch_size = 20
maxiters = 150

# def initmask(seqlen,cur_batchsize):
#     return torch.tensor([[[0 if j<=i else -1*np.inf for j in range(seqlen)] for i in range(seqlen)] for x in range(cur_batchsize*nhead)],device=device)

class positionalencoding(torch.nn.Module):
    def __init__(self):
        super().__init__()
        position = torch.arange(max_len,device=device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dmodel, 2,device=device) * (-np.log(10000.0) / dmodel))
        self.pe = torch.zeros(1, max_len, dmodel,device=device)
        self.pe[0, :, 0::2] = torch.sin(position * div_term)
        self.pe[0, :, 1::2] = torch.cos(position * div_term)
    
    def forward(self,vectorinput):
        vectorinput += self.pe[0,:vectorinput.size(1)]
        return vectorinput
    
class selfattention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.soft = torch.nn.Softmax(dim=2)
        self.KLinear = torch.nn.Linear(dmodel,dk,device=device)
        self.QLinear = torch.nn.Linear(dmodel,dk,device=device)
        self.VLinear = torch.nn.Linear(dmodel,dv,device=device)
        self.reallign = torch.nn.Linear(dv,dmodel,device=device)

    def forward(self,inputs,iternum:int | None=None):
        K = self.KLinear(inputs)
        Q = self.QLinear(inputs)
        V = self.VLinear(inputs)
        Kt = torch.transpose(K,1,2)
        x = torch.matmul(Q,Kt)/(dk**(1/2))
        if(iternum!=None):
            xt = torch.permute(x,(1,0,2))
            seqlen = len(xt)
            for i in range(seqlen):
                if(i>iternum):
                    xt[i].fill_(-1e9)
                    
        return self.reallign(torch.matmul(self.soft(x),V))

class MHA(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_heads = [selfattention() for _ in range(nhead)]
        self.reallign = torch.nn.Linear(dmodel*nhead,dmodel,device=device)

    def forward(self,input,iternum:torch.Tensor|None=None):
        MHAout = torch.cat([head(input,iternum) for head in self.attention_heads],dim=2)
        return self.reallign(MHAout)

class crossattentionhead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.soft = torch.nn.Softmax(dim=2)
        self.KLinear = torch.nn.Linear(dmodel,dk,device=device)
        self.QLinear = torch.nn.Linear(dmodel,dk,device=device)
        self.VLinear = torch.nn.Linear(dmodel,dv,device=device)
        self.reallign = torch.nn.Linear(dv,dmodel,device=device)
    
    def forward(self,decoderinputs,encoderoutputs):
        K = self.KLinear(encoderoutputs)
        Q = self.QLinear(decoderinputs)
        V = self.VLinear(encoderoutputs)
        Kt = torch.transpose(K,1,2)
        return self.reallign(torch.matmul(self.soft(torch.matmul(Q,Kt)/(dk**(1/2))),V))

class CrossAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_heads = [crossattentionhead() for _ in range(nhead)]
        self.reallign = torch.nn.Linear(dmodel*nhead,dmodel,device=device)

    def forward(self,input,encoderout):
        return self.reallign(torch.cat([head(input,encoderout) for head in self.attention_heads],dim=2))
    
class FeedForward(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.feedforward = torch.nn.Sequential(
            torch.nn.Linear(dmodel,ffnn_hidden_dim,device=device),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.1),
            torch.nn.Linear(ffnn_hidden_dim,ffnn_hidden_dim,device=device),
            torch.nn.ReLU(),
            torch.nn.Linear(ffnn_hidden_dim,dmodel,device=device)
        )
    
    def forward(self,inputs):
        return self.feedforward(inputs)