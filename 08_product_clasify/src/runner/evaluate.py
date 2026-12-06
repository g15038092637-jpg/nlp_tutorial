'''
    评估代码
'''
'''
主要是用于在测试集上测试，然后得到accuracy，precision，recall，f1分数
'''
from enum import StrEnum

import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, BertForSequenceClassification, DataCollatorWithPadding

from configuration import config
from preprocess.dataset import get_dataset
class Metric(StrEnum):
    ACCURACY = 'accuracy'
    PRECISION = 'precision'
    RECALL = 'recall'
    F1 = 'f1'
#先定义核心代码
def evaluate(model,dataloader,device,metrics):
    #从dataloader里面取数据
    model.eval()
    all_preds = []
    all_labels = []
    for batch in tqdm(dataloader,desc='评估'):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        with torch.no_grad():
            outputs = model(input_ids,attention_mask=attention_mask)
            #outputs输出会有loss,logits,hidden_state,attentions
            preds = torch.argmax(outputs.logits,dim = 1)
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())
    results = {}
    for metric in metrics:
        if metric == Metric.ACCURACY:
            results[Metric.ACCURACY] = accuracy_score(all_labels,all_preds)
        elif metric == Metric.PRECISION:
            results[Metric.PRECISION] = precision_score(all_labels,all_preds,average='weighted',zero_division=0)
        elif metric == Metric.RECALL:
            results[Metric.RECALL] = recall_score(all_labels,all_preds,average='weighted',zero_division=0)
        elif metric == Metric.F1:
            results[Metric.F1] = f1_score(all_labels,all_preds,average='weighted',zero_division=0)
    return results

def run_evalation():
    '''加载模型并在测试集上评估，输出指标结果'''
    #1.加载设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #2.加载预训练好的模型
    model = BertForSequenceClassification.from_pretrained(config.get_saved_model_dir()).to(device)
    #3.构建测试集
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_DIR/"bert-base-chinese")
    test_dataset = get_dataset("test").select(range(200))
    test_dataset.set_format(type="torch")
    collate_fn = DataCollatorWithPadding(tokenizer=tokenizer)
    dataloader = DataLoader(test_dataset,batch_size=32,shuffle=False,collate_fn=collate_fn)

    #4.评估并打印
    metrics = [Metric.ACCURACY,Metric.PRECISION,Metric.RECALL,Metric.F1]
    results = evaluate(model,dataloader,device,metrics)
    print("======= 评估结果 =======")
    for name,value in results.items():
        print(f"{name}: {value:.4f}")
    print("========================")


if __name__ == '__main__':
    run_evalation()
