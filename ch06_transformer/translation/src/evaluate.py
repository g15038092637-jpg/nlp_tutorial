'''
    模型评估
'''
import torch
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm

from config import *
from tokenizer import ZhTokenizer, EnTokenizer
from model import TranslationModel
from dataset import get_dataloader
from predict import predict_batch

#先定义核心代码，直接把需要的东西往里面乱加就行，然后再定义一个主函数主要是定义核心代码里需要的东西
def evaluate(model,test_loader,tgt_tokenizer,device):
    predictions = []
    references = []
    with torch.no_grad():
        for inputs,targets in tqdm(test_loader,desc = "评估"):
            #inputs是用来给predict预测的
            inputs = inputs.to(device)
            #targets是用来加入到reference列表的
            targets = targets.tolist()
            #1.前向传播
            batch_result = predict_batch(model,inputs,tgt_tokenizer,device)
            #把预测出来的东西加入到prediction里面
            predictions.extend(batch_result)
            #因为翻译允许，翻译出来的句子有好几句匹配，所以一个汉语里面对应的译文是个二维列表，如果加上
            #batch的话就是一个三维的列表了
            references.extend([[target[1:target.index(tgt_tokenizer.eos_id)]]for target in targets])
        return corpus_bleu(references, predictions)

#评估主流程
def run_evaluation():
    #1.定义设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #2.创建分词器
    zh_tokenizer = ZhTokenizer.from_vocab(MODELS_DIR/ZH_VOCAB_FILE)
    en_tokenizer = EnTokenizer.from_vocab(MODELS_DIR/EN_VOCAB_FILE)
    #3.加载模型
    model=TranslationModel(
        zh_tokenizer.vocab_size,en_tokenizer.vocab_size,
        zh_tokenizer.pad_id,en_tokenizer.pad_id
    ).to(device)
    state_dict = torch.load(MODELS_DIR/BEST_MODEL)
    model.load_state_dict(state_dict)
    print('模型加载成功')
    #4.创建测试加载器
    test_loader = get_dataloader(train=False)
    #5.评估
    bleu = evaluate(model, test_loader, en_tokenizer, device)
    print("评估结果：BLEU-",bleu)

if __name__ == '__main__':
    run_evaluation()
