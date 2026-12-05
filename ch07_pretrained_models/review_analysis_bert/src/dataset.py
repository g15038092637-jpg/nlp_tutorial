'''
数据集和数据加载器
'''
from ch07_pretrained_models.review_analysis_bert.src.config import DATA_DIR

'''
先从路径中把处理好的数据加载进来，然后直接给dataloader就可以了，dataloader需要
传入dataset，batch_size,shuffle
'''
import torch
from torch.utils.data import DataLoader
from config import *
from datasets import load_from_disk

def get_dataloader(train = True):
    path =str(PROCESSED_DATA_DIR/(TRAIN_DATA_FILE if train else TEST_DATA_FILE))
    dataset = load_from_disk(path)
    #转成向量
    dataset.set_format(type='torch')
    dataloader = DataLoader(dataset,batch_size=BATCH_SIZE,shuffle=True)
    return dataloader

