'''
    预测
'''
import torch
from transformers import AutoTokenizer, BertForSequenceClassification

from configuration import config


class Predictor:
    def __init__(self, device, model, tokenizer):
        self.device = device
        self.model = model.to(device)
        self.tokenizer = tokenizer
        with open(config.SAVE_MODELS_DIR / 'labels.txt', encoding='utf-8') as f:
            self.labels = f.read().splitlines()

    def predict(self, text: str | list[str]) -> str | list[str]:
        single_text = isinstance(text, str)
        texts = [text] if single_text else text
        if not texts:
            return []
        encoded = self.tokenizer(
            texts, padding=True, truncation=True, max_length=config.MAX_SEQ_LEN,
            return_tensors='pt',
        )
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        ids = predict_batch(self.model, input_ids, attention_mask).tolist()
        labels = [self.labels[index] for index in ids]
        return labels[0] if single_text else labels

#先预测直接输入的model，input_ids,attention_mask
def predict_batch(model,input_ids,attention_mask):
    model.eval()
    #进行前向传播得到outputs，从里面用贪心拿到logits最大的那个，return
    with torch.no_grad():
        outputs = model(input_ids,attention_mask=attention_mask)
        preds = torch.argmax(outputs.logits,dim = 1)
        return preds
def predict_text(text,model,tokenizer,device,id2label):
    #先对输入的文本进行分词
    encoded = tokenizer(
        [text],
        padding = 'max_length',
        max_length = config.MAX_SEQ_LEN,
        truncation = True,
        return_tensors = 'pt',
    )
    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)
    preds = predict_batch(model,input_ids,attention_mask)
    pred_id = preds[0].item()
    pred_label = id2label[pred_id]
    return pred_id,pred_label

def run_predict():
    '''
    定义预测主函数，并且定于函数需要的东西
    '''
    #1.设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.定义id2word
    with open(config.SAVE_MODELS_DIR / 'labels.txt', encoding='utf-8') as f:
        all_labels = f.read().splitlines()
    id2word = {id:word for id,word in enumerate(all_labels)}
    #3.从训练好的地方加载model
    model = BertForSequenceClassification.from_pretrained(config.get_saved_model_dir()).to(device)
    #4.加载分词器
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_DIR / 'bert-base-chinese')

    #命令行输入
    print("请输入商品标题（输入q或quit 退出）：")
    while True:
        text = input("请输入").strip()
        if text.lower() in ["q","quit"]:
            break
        if not text:
            continue
        pred_id,pred_label = predict_text(text,model,tokenizer,device,id2word)
        print(f"预测类别ID: {pred_id}，类别名称: {pred_label}")


if __name__ == '__main__':
    run_predict()
