'''
    推理预测
'''
import torch
from transformers import BertTokenizer

from ch07_pretrained_models.review_analysis_bert.src.model import ReviewAnalysisModel
from config import *
from ch07_pretrained_models.review_analysis_bert.src.config import MAX_SEQ_LEN

'''
先核心代码，model，inputs，device，然后把输入给model得到一个outputs它是一个一维的数字
是cls768维的向量在经过线性映射到1个数字的，然后把这个数字经过sigmoid到0-1得到一个list
一会用于写置信度
'''
def predict_batch(model,inputs,device):
    model.eval()
    with torch.no_grad():
        inputs = {k:v.to(device)for k,v in inputs.items()}
        outputs = model(**inputs)
    #将预测结果转换成正类概率
    batch_result = torch.sigmoid(outputs).tolist()
    return batch_result

#定义预测主流程,这一步主要是用于接收用户的输入文本，进行分词，然后给主函数让它用
def predict(text,model,tokenizer,device):
    #1.处理输入的文本
    inputs = tokenizer(text,padding = 'max_length',max_length = MAX_SEQ_LEN,return_tensors='pt')
    #2.把切分好的数据给核心代码
    result = predict_batch(model,inputs,device)
    #3.因为输入的都是一句话，所以只取result的第一列就行
    return result[0]
#构建训练函数
def run_predict_app():
    #1.定义设备
    device= torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.创建分词器
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    #3.加载模型
    model = ReviewAnalysisModel().to(device)
    state_dict = torch.load(MODEL_DIR/BEST_MODEL)
    model.load_state_dict(state_dict)
    print("模型加载成功")

    #4.运行
    print("欢迎使用评论情感模型，请输入一句评论，按q或者quit退出...")
    while True:
        user_input = input("请输入：")
        if user_input in ["q","quit"]:
            print("欢迎下次使用")
            break
        if user_input.strip() == '':
            print("请输入有效内容：")
            continue

        result = predict(user_input,model,tokenizer,device)
        if result>0.5:
            print(f"正向，置信度{result:.6f}")
        else:
            print(f"负向，置信度{result:.6f}")
