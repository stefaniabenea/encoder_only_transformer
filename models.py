import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, embed_size, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, embed_size)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_size, 2).float() * (-math.log(10000.0) / embed_size))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) 
        self.register_buffer('pe', pe)

    def forward(self, x):
        
        x = x + self.pe[:, :x.size(1), :]
        return x
    
class EncoderOnlyTransformer(nn.Module):
    def __init__(self, embed_size, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings= vocab_size, embedding_dim=embed_size)
        self.pe = PositionalEncoding(embed_size = embed_size)
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=embed_size, nhead=2, dim_feedforward=256, dropout=0.3, batch_first=True)
        self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=2)
        self.fc = nn.Linear(in_features=embed_size, out_features=4)
        self.dropout = nn.Dropout(0.4)
    def forward(self,x, attention_mask=None):
        if attention_mask is not None:
            src_key_padding_mask = attention_mask == 0
        else:
            src_key_padding_mask = None
        embedded = self.embedding(x)
        embedded = self.dropout(embedded)
        position_encoded = self.pe(embedded)
        # transormer returns [B, seq_len, embed_size]
        output = self.transformer(position_encoded, src_key_padding_mask=src_key_padding_mask)
        pooled = output[:, 0, :] 
        logits = self.fc(pooled)
        return logits