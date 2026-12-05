'''
    模型
'''
'''
模型很简单里面就是一个bert，还有一个线性层，bert接收的输入是一个input_ids,还有token_type_ids
attention_mask，就能得到输出，拿出来输出的pooler_output，然后对它进行降维
'''
import torch
import torch.nn as nn
from config import *
from transformers import AutoModel
#自定义模型
class ReviewAnalysisModel(nn.Module):
    def __init__(self):
        super().__init__()
        #定义一个bert，还有一个线性层
        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        #线性层
        self.classifier = nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self,input_ids,token_type_ids,attention_mask):
        #得到输出，里面是一个大字典
        output = self.bert(input_ids,token_type_ids,attention_mask)
        #2.得到里面cls向量
        cls_hidden_state = output.pooler_output
        #3.对它过线性层
        result = self.classifier(cls_hidden_state).squeeze(-1)
        return result