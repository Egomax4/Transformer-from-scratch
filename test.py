import torch
from torchtext.vocab import build_vocab_from_iterator, Vocab
from torch.utils.data import Dataset, DataLoader
from nltk.tokenize import word_tokenize
import re
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from utils import positionalencoding,nhead,device,dmodel,nlayers,vectorlen,MHA,selfattention,FeedForward,CrossAttention,crossattentionhead,maxoutputlen,START_TOKEN,END_TOKEN,PAD_TOKEN,UNKNOWN_TOKEN,batch_size
from decoder import Decoder,DecoderBlock
from encoder import Encoder,EncoderBlock
from train import Transformer,EnFrDataset,Tokenize
from torchmetrics.text.rouge import ROUGEScore
from torchmetrics.text.bleu import BLEUScore

# Model:Transformer = torch.load("Transformer_model_1.pt")
# Model:Transformer = torch.load("Transformer_model_2.pt")
Model:Transformer = torch.load("Transformer_model_3.pt")

with open("ted-talks-corpus/train.en") as f:
    EnData = f.read()

with open("ted-talks-corpus/train.fr") as f:
    FrData = f.read()

traindataset = EnFrDataset(EnData,FrData,Model.Envocabulary,Model.Frvocabulary)
traindataloader = DataLoader(traindataset,batch_size=batch_size,shuffle=False)

with open("ted-talks-corpus/test.en") as f:
    EnData = f.read()

with open("ted-talks-corpus/test.fr") as f:
    FrData = f.read()
    
testdataset = EnFrDataset(EnData,FrData,Model.Envocabulary,Model.Frvocabulary)
testdataloader = DataLoader(testdataset,batch_size=1,shuffle=False)
loss_fn = torch.nn.CrossEntropyLoss()

train_losses = []
test_losses = []
train_bleu_scores = []
train_rouge_scores = []
test_bleu_scores = []
test_rouge_scores = []
fileoutput = []
Model.eval()
train_dataloader_len = len(traindataloader)
test_dataloader_len = len(testdataloader)
rouge_scorer = ROUGEScore()
bleu_scorer = BLEUScore(smooth=True)
with torch.no_grad():
    test_loss = 0
    test_rouge = {}
    test_bleu = 0
    for batch_num,(Ensentence,Frsentence) in tqdm(enumerate(testdataloader),desc="test set",total=test_dataloader_len):
        pred = Model(Ensentence,Frsentence)
        pred = torch.permute(pred,(1,2,0))
        loss = loss_fn(pred,Frsentence)
        test_loss+=loss
        target = [[testdataset.Frvocabulary.lookup_token(int(index)) for index in sentence] for sentence in Frsentence]
        pred = torch.argmax(pred,dim=1).detach().tolist()
        pred = [[testdataset.Frvocabulary.lookup_token(int(index)) for index in sentence] for sentence in pred]
        for i in range(len(pred)):
            if(test_rouge == {}):
                test_rouge = rouge_scorer(pred[i],target[i])
            else:
                cur_rouge = rouge_scorer(pred[i],target[i])
                for i in test_rouge:
                    test_rouge[i]+=cur_rouge[i]
        
        for i in range(len(pred)):
            cur_bleu_score = bleu_scorer(pred[i],target[i])
            sentence = ""
            modsent = Ensentence[i].detach().tolist()
            for j in modsent:
                sentence+=(traindataset.Envocabulary.lookup_token(j)+" ")
            sentence+=": "
            fileoutput.append(f"{sentence}{cur_bleu_score}\n")
            test_bleu += cur_bleu_score
    test_loss = test_loss/test_dataloader_len
    print(f"{test_loss=}")
    test_bleu = test_bleu/test_dataloader_len
    print(f"{test_bleu=}")
    test_rouge = {i:test_rouge[i]/test_dataloader_len for i in test_rouge}
    print(f"{test_rouge=}")
    f = open("test_bleu.txt","w")
    f.writelines(fileoutput)
    f.close()
    f = open("scores.txt","w")
    f.write(f"Loss = {test_loss}\nBleu = {test_bleu}\nROUGE = {test_rouge}")
    f.close()
