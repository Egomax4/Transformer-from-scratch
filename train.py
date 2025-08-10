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

def Tokenize(sentence):
    sentence = re.sub("' "," ",sentence)
    sentence = re.sub('"',"",sentence)
    sentence = re.sub("[“.?\n!@#$%&()*:;/,<>-_+-=”]"," ",sentence)
    sentence = re.sub(" +"," ",sentence)
    tokenized_sentence=word_tokenize(sentence)
    return tokenized_sentence

class Transformer(torch.nn.Module):
    def __init__(self,Envocabulary,Frvocabulary):
        super().__init__()
        self.Envocabulary = Envocabulary
        Envocablen = len(Envocabulary)
        self.Frvocabulary = Frvocabulary
        Frvocablen = len(Frvocabulary)
        self.encoder = Encoder(Envocablen)
        self.decoder = Decoder(Frvocablen,Frvocabulary[START_TOKEN],Frvocabulary[END_TOKEN])
    
    def forward(self, inputs, outputs:torch.Tensor|None=None):
        x = self.encoder(inputs)
        x = self.decoder(x,outputs)
        return x
    
class EnFrDataset(Dataset):
    def __init__(self,EnData:str,FrData:str,Envocabulary:Vocab|None=None,Frvocabulary:Vocab|None=None):
        AllEnsentences = EnData.lower().split("\n")
        AllFrsentences = FrData.lower().split("\n")
        datasetsize = len(AllEnsentences)
        self.Ensentences = [Tokenize(i) for i in AllEnsentences if len(i.split())>=5 and len(i.split())<100]
        self.Frsentences = [Tokenize(AllFrsentences[i]) for i in range(datasetsize) if len(AllEnsentences[i].split())>=5 and len(AllEnsentences[i].split())<100]
        # print(len(AllEnsentences),len(AllFrsentences))
        # print(len(self.Ensentences),len(self.Frsentences))
        
        if Envocabulary==None:
            self.Envocabulary = build_vocab_from_iterator(self.Ensentences, specials=[START_TOKEN, END_TOKEN, UNKNOWN_TOKEN, PAD_TOKEN])
            self.Envocabulary.set_default_index(self.Envocabulary[UNKNOWN_TOKEN])
        else:
            self.Envocabulary = Envocabulary

        if Frvocabulary==None:
            self.Frvocabulary = build_vocab_from_iterator(self.Frsentences, specials=[START_TOKEN, END_TOKEN, UNKNOWN_TOKEN, PAD_TOKEN])
            self.Frvocabulary.set_default_index(self.Frvocabulary[UNKNOWN_TOKEN])
        else:
            self.Frvocabulary = Frvocabulary

        combineddata = list(zip(self.Ensentences,self.Frsentences))
        combineddata = sorted(combineddata,key=lambda x:len(x[0]))
        lendata = len(self.Ensentences)

        for batchnum in range(1,lendata//batch_size):
            Enmaxlen = len(combineddata[(batchnum*batch_size) - 1][0])
            Frmaxlen = len(max(combineddata[(batchnum-1)*batch_size:batchnum*batch_size],key=lambda x:len(x[1]))[1])
            for j in range((batchnum-1)*batch_size,batchnum*batch_size):
                curEnlen = len(combineddata[j][0])
                curFrlen = len(combineddata[j][1])
                combineddata[j][0].insert(0,START_TOKEN)
                combineddata[j][0].append(END_TOKEN)
                combineddata[j][1].insert(0,START_TOKEN)
                combineddata[j][1].append(END_TOKEN)
                for _ in range(Enmaxlen-curEnlen):
                    combineddata[j][0].append(PAD_TOKEN)
                for _ in range(Frmaxlen-curFrlen):
                    combineddata[j][1].append(PAD_TOKEN)

        Enmaxlen = len(combineddata[-1][0])
        Frmaxlen = len(combineddata[-1][1])
        for j in range((batchnum-1)*batch_size,lendata):
            curEnlen = len(combineddata[j][0])
            curFrlen = len(combineddata[j][1])
            combineddata[j][0].insert(0,START_TOKEN)
            combineddata[j][0].append(END_TOKEN)
            combineddata[j][1].insert(0,START_TOKEN)
            combineddata[j][1].append(END_TOKEN)
            for _ in range(Enmaxlen-curEnlen):
                combineddata[j][0].append(PAD_TOKEN)
            for _ in range(Frmaxlen-curFrlen):
                combineddata[j][1].append(PAD_TOKEN)

        self.newEnsentences = [[self.Envocabulary[word] for word in sentence[0]] for sentence in combineddata]
        self.newFrsentences = [[self.Frvocabulary[word] for word in sentence[1]] for sentence in combineddata]

    def __len__(self):
        return len(self.newEnsentences)

    def __getitem__(self, index):
        return (torch.tensor(self.newEnsentences[index],device=device),torch.tensor(self.newFrsentences[index],device=device))

with open("ted-talks-corpus/train.en") as f:
    EnData = f.read()

with open("ted-talks-corpus/train.fr") as f:
    FrData = f.read()

if __name__ == "__main__":
    traindataset = EnFrDataset(EnData,FrData)
    traindataloader = DataLoader(traindataset,batch_size=batch_size,shuffle=False)

    TransformerModel = Transformer(traindataset.Envocabulary,traindataset.Frvocabulary)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(TransformerModel.parameters())

    train_dataloader_len = len(traindataloader)
    epoch_count = 5
    train_losses = []
    
    for epoch_num in range(1,epoch_count+1):
        TransformerModel.train()
        total_loss = 0
        for batch_num,(Ensentence,Frsentence) in tqdm(enumerate(traindataloader),desc="training",total=train_dataloader_len):
            # if(batch_num<1350):
            #     continue
            optimizer.zero_grad()
            pred = TransformerModel(Ensentence,Frsentence)
            pred = torch.permute(pred,(1,2,0))
            loss = loss_fn(pred,Frsentence)
            with torch.no_grad():
                total_loss+=loss
            loss.backward()
            optimizer.step()
            torch.cuda.empty_cache()
        train_loss = total_loss/train_dataloader_len
        print(f"{train_loss=}")
        train_losses.append(train_loss)

    torch.save(TransformerModel,"Transformer_model.pt")
    epochs = [i+1 for i in range(epoch_count)]
    for i in range(epoch_count):
        train_losses[i] = train_losses[i].cpu().detach().numpy()
    plt.plot(epochs,train_losses)
    plt.title("Train")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig("Transformer_Losses.png")