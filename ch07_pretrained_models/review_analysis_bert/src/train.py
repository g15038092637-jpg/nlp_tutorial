'''
    训练
'''
'''
先定义训练一轮的，for batch就行，然后batch里面的数据已经是在预处理经过tokenizer处理好的
inputs里面有input_ids,token_type_ids,attention_mask,labels,inputs为前三个，然后labels给
targets,然后进行前向传播，得到output，在model的前向传播哪里return的是已经经过线性层的一维列表
把它和targets直接算损失，然后loss.backward,loss.step,optimizer.zero_grad()
'''
import time

import torch
from torch import nn, optim

from config import *
from dataset import get_dataloader
from model import ReviewAnalysisModel

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

#训练一个轮次
def train_one_epoch(model,train_dataloader,loss_fn,optimizer,device):
    model.train()
    total_loss = 0
    #开始for循环训练
    for batch in tqdm(train_dataloader,desc = '训练'):
        inputs = {k: v.to(device) for k,v in batch.items()}
        targets = inputs.pop('labels')
        #前向传播
        outputs = model(**inputs)

        #计算损失
        loss = loss_fn(outputs,targets)

        #3.反向传播
        loss.backward()

        #4.更新参数
        optimizer.step()

        #5.梯度清零
        optimizer.zero_grad()

        #计算总损失
        total_loss += loss.item()
    return total_loss/len(train_dataloader)

#定义核心代码需要的数据，model,train_dataloader,device,loss_fn,optimizer
def train():
    #1. 定义设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #2.定义model
    model = ReviewAnalysisModel().to(device)

    #3.定义dataloader
    train_loader = get_dataloader(train = True)

    #4.定义损失函数和优化器
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(),)
    #5.创建一个写入器
    writer = SummaryWriter(LOG_DIR/time.strftime('%Y-%m-%d_%H-%M-%S'))

    #6.开始训练
    min_loss = float('inf')
    for epoch in range(EPOCHS):
        print(f"=========== EPOCH {epoch+1} ==========")
        train_loss = train_one_epoch(model,train_loader,loss_fn,optimizer,device)
        print(f"train_loss: {train_loss}")
        writer.add_scalar('train_loss',train_loss,epoch+1)

        #保存最优模型
        if train_loss < min_loss:
            min_loss = train_loss
            torch.save(model.state_dict(),MODEL_DIR/BEST_MODEL)
            print("最优模型已保存")
    writer.close()