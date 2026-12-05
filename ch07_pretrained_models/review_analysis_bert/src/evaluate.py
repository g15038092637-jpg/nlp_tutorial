'''
    模型逻辑：准确率
'''
'''
定义核心代码，把model，test_loader,device写入，然后把输入处理一下，把targets拿出来，
然后把inputs解包给predict batch函数得到b个0-1的数，然后统计正确的个数
'''
import torch
from tqdm import tqdm

from config import *
from model import ReviewAnalysisModel
from dataset import get_dataloader
from predict import predict_batch
def evaluate(model,test_loader,device):
    correct_num = 0
    total_num = 0
    model.eval()
    with torch.no_grad():
        for batch in tqdm(test_loader,desc = '评估'):
            inputs = {k:v.to(device)for k,v,in batch.items()}
            targets = inputs.pop('targets')
            #要对输出targets原来是tensor的，现在要对它转成list一会好计算对的个数
            targets = targets.tolist()
            #模型前向传播得到的是cls向量映射到1个数字的列表，然后在predict batch里
            #对它进行了sigmoid把它转成了0-1的置信度
            #直接对inputs进行预测，因为在predict_batch已经变成了置信度
            batch_result = predict_batch(model,inputs,device)
            #逐个对比reslut里面的值大于0.5算1
            for result,target in zip(batch_result,targets):
                pred_label = 1 if result>0.5 else 0
                if pred_label == target:
                    correct_num += 1
                total_num += 1
    #返回正确率
    return correct_num/total_num

#评估整流程,要把核心代码需要的东西导入进来，model,test_loader,device
def run_evaluate():
    #1.定义device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.定义test数据集
    test_loader = get_dataloader(train = False)
    #3.加载模型,要从bestmodel里面读取数据
    model = ReviewAnalysisModel()
    state_dict = torch.load(MODEL_DIR / BEST_MODEL)
    model.load_state_dict(state_dict)
    print("模型加载成功")
    # 3. 创建测试集加载器
    test_loader = get_dataloader(train=False)

    # 4. 评估
    acc = evaluate(model, test_loader, device)
    print("评估结果：准确率-", acc)