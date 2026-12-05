'''
训练过程
'''
'''
编码器输出的是中文，解码器接收的英文的[:,:-1]的英文向量，tgt_output为[:,1:]的向量，然后根据
交叉熵算损失，反向传播计算梯度
'''
import time

import torch
from torch import nn, optim

from config import *
from dataset import get_dataloader
from model import TranslationModel
from tokenizer import ZhTokenizer, EnTokenizer

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

#先训练一个轮次，从dataloader里面取出输入和tgt，因为之前没有对target进行处理，所以
#在这一阶段要对它分开进行输入和目标处理，目标用于算损失,因为前面的对data list进行了pad填充
#多以里面有很多0，要对其进行掩码处理
#训练要传入模型，dataloader，loss_fn,优化器optimizer,device
def train_one_epoch(model,train_loader,loss_fn,optimizer,device):
    model.train()
    total_loss = 0
    for inputs,targets in tqdm(train_loader):
        inputs = inputs.to(device)
        targets = targets.to(device)
        #参数和掩码都准备好了，一会创建model的时候就不用往里面传了
        #参数准备，为前向传播准备参数

        decoder_inputs = targets[:,:-1]
        decoder_targets = targets[:,1:]
        #各种掩码怎么取True，False
        src_pad_mask = (inputs == model.src_padding_idx)
        tgt_pad_mask = (decoder_inputs == model.tgt_padding_idx)
        tgt_mask = model.transformer.generate_square_subsequent_mask(decoder_inputs.shape[1]).bool().to(device)
        #进行前向传播,因为model里面已经有很多模型了，前向传播得到的结果应该是解码器的输出了
        #输入的都是NL，经过词嵌入层才会变成三维
        decoder_outputs = model(
            inputs,
            decoder_inputs,
            src_pad_mask=src_pad_mask,
            tgt_pad_mask=tgt_pad_mask,
            tgt_mask=tgt_mask,
        )

        #计算损失,loss_fn需要把位置当行转成位置当列来用
        loss = loss_fn(decoder_outputs.transpose(1,2),decoder_targets)
        #反向传播
        loss.backward()
        #更新参数
        optimizer.step()
        #梯度清零
        optimizer.zero_grad()

        #计算一下总损失
        total_loss += loss.item()
    #计算一下平均损失
    return total_loss / len(train_loader)
#整体训练，这次外围的for循环对应的是batch的个数
def train():
    #首先要把一轮循环用到的东西要定义出来，model,loss_fn,optimizer,dataload,device
    #此外model的词嵌入层还需要词表的大小用来创建词嵌入表
    #1.定义设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #2.定义dataloader
    train_loader = get_dataloader(train = True)
    #3.定义分词器
    zh_tokenizer = ZhTokenizer.from_vocab(MODELS_DIR/ZH_VOCAB_FILE)
    en_tokenizer = EnTokenizer.from_vocab(MODELS_DIR/EN_VOCAB_FILE)
    #4.定义模型
    model = TranslationModel(
        zh_tokenizer.vocab_size,en_tokenizer.vocab_size,
        zh_tokenizer.pad_id,en_tokenizer.pad_id,
    ).to(device)
    #5.定义loss_fn和优化器
    loss_fn = nn.CrossEntropyLoss(ignore_index = en_tokenizer.pad_id).to(device)
    optimizer = optim.Adam(model.parameters(),lr =LEARNING_RATE)
    #6.创建一个写入器
    writer = SummaryWriter(LOGS_DIR/time.strftime("%Y-%m-%d_%H-%M-%S"))

    #7.开始训练
    min_loss = float('inf')
    for epoch in range(10):
        print(f"=========== EPOCH {epoch + 1} ==========")
        train_loss = train_one_epoch(model,train_loader,loss_fn,optimizer,device)
        print(f"Train Loss: {train_loss:.6f}")
        writer.add_scalar('Loss',train_loss,epoch+1)
        #保存最优模型
        if train_loss < min_loss:
            min_loss = train_loss
            torch.save(model.state_dict(),MODELS_DIR/BEST_MODEL)
            print("模型保存成功")
    writer.close()

if __name__ == "__main__":
    train()
