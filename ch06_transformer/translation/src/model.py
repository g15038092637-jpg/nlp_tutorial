'''
模型结构
'''
'''
第一步输入的id列表要先经过embedding转成向量，然后经过position位置编码层增加位置信息得到三维向量
再传给编码器,编码器输出的memory和他们的维度一样，因为经过了填充
所以要对pad进行mask遮盖，解码器同样也要接收英文的填充，英文同时还有进行因果掩码防止前面的
token看到后面的信息所以相当于tgt有两个mask
'''
import math
import torch
import torch.nn as nn
from config import *

class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len = MAX_SEQ_LEN):
        super().__init__()
        #要先定义编码矩阵
        pe = torch.zeros(max_len,d_model)
        #按公式逐个计算
        for pos in range(max_len):
            for _2i in range(0,d_model,2):
                pe[pos,_2i] = math.sin(pos/(10000**(_2i/d_model)))
                pe[pos,_2i+1] = math.cos(pos/(10000**(_2i/d_model)))
        #训练的时候也要把这个位置编码也要读到设备里，所以要存进缓冲区
        self.register_buffer('pe',pe)
        #前向传播，向量进入位置编码矩阵后进行操作，要看输入一句话里面词的个数L，然后截取位置矩阵的
        #前L个直接进行相加
    def forward(self, x):
        #获取当前序列的长度L
        seq_len = x.size(1)
        #截取位置编码矩阵的前L行
        part_pe = self.pe[0:seq_len]
        #维度不一样直接广播
        return x + part_pe
#自定义模型
class TranslationModel(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size,src_padding_idx = 0,tgt_padding_idx = 0):
        #要定义embedding层和位置编码层，还有transformer层，linear层
        #中文，英文词嵌入矩阵的大小要用到src的大小和dim_model，肯定需要各种填充
        super().__init__()
        self.src_padding_idx = src_padding_idx
        self.tgt_padding_idx = tgt_padding_idx
        #定义词嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, DIM_MODEL, padding_idx=src_padding_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, DIM_MODEL, padding_idx=tgt_padding_idx)
        #位置编码层,位置编码是开始就定义好的，后面根据位置直接来相加，它的大小
        self.pos_encoding = PositionalEncoding(DIM_MODEL, MAX_SEQ_LEN)
        #Transformer层
        self.transformer =nn.Transformer(
            d_model=DIM_MODEL,
            nhead = NUM_HEADS,
            num_encoder_layers = NUM_ENCODER_LAYERS,
            num_decoder_layers = NUM_DECODER_LAYERS,
            batch_first = True,
        )
        #线性层(整体特征输出，映射到词表范围)，接收的是BTdimmodel大小，要映射到词表大小
        self.linear = nn.Linear( DIM_MODEL,tgt_vocab_size)
    #前向传播，输入src-[N,S],tgt-(N,T)
    def forward(self,src,tgt,src_pad_mask,tgt_pad_mask,tgt_mask):
        #编码,src输入进去会得到memory向量
        memory = self.encode(src,src_pad_mask)
        #解码,输入tgt得到一个BL+tgt_vocab大小的向量
        output = self.decode(tgt,memory,tgt_pad_mask =tgt_pad_mask,tgt_mask = tgt_mask,memory_pad_mask = src_pad_mask)
        return output
    #src_pad_mask是在注意力那边用到的
    def encode(self,src,src_pad_mask):
        #1.N,S先经过词嵌入层,得到N,S,E
        embed = self.src_embedding(src)
        #2.经过位置编码，N,S,E -->N,S,E
        input = self.pos_encoding(embed)
        #Transformer编码器前向传播
        memory = self.transformer.encoder(src = input,src_key_padding_mask=src_pad_mask)
        return memory
    #解码 输入的也是N,T-->N,T,vocab size,还用输入memory,同时还要三个掩码
    def decode(self,tgt,memory,tgt_pad_mask,memory_pad_mask,tgt_mask):
        #词嵌入层，输入NT,还有memory-NSE
        embed = self.tgt_embedding(tgt)
        #位置编码层，输入NTE-->NTE
        input = self.pos_encoding(embed)
        #transformer层前向传播，得到NNTE
        output = self.transformer.decoder(
            tgt=input,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=memory_pad_mask,
        )
        outputs = self.linear(output)
        return outputs

if __name__ == '__main__':
    # 定义参数
    batch_size = 32
    d_model = 64
    src_len = 10
    tgt_len = 15
    src_vocab_size = 1000  # 词表大小
    tgt_vocab_size = 1500

    # 定义数据
    src = torch.randint(src_vocab_size, (batch_size, src_len))
    tgt = torch.randint(tgt_vocab_size, (batch_size, tgt_len))

    # 定义模型
    model = TranslationModel(src_vocab_size, tgt_vocab_size)

    # 定义掩码
    padding_id = 0
    src_pad_mask = (src == padding_id)
    tgt_pad_mask = (tgt == padding_id)
    tgt_mask = model.transformer.generate_square_subsequent_mask(tgt_len).bool()

    # 前向传播
    output = model(src, tgt, src_pad_mask=src_pad_mask, tgt_mask=tgt_mask, tgt_pad_mask=tgt_pad_mask)

    print(output.shape)