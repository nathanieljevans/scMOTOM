import torch
import torch.nn as nn




class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, layers, channels, dropout):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.layers = layers
        self.channels = channels
        self.dropout = dropout

        seq = [torch.nn.Linear(in_dim, channels), 
               torch.nn.GELU(), 
               torch.nn.Dropout(dropout), 
               torch.nn.LayerNorm(channels)]

        for i in range(layers - 1):
            seq.append(torch.nn.Linear(channels, channels))
            seq.append(torch.nn.GELU())
            seq.append(torch.nn.Dropout(dropout))
            seq.append(torch.nn.LayerNorm(channels))

        seq.append(torch.nn.Linear(channels, out_dim))

        self.seq = torch.nn.Sequential(*seq) 

    def forward(self, x):
        return self.seq(x)