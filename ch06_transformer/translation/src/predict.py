'''
推理预测，应用程序
'''
'''
首先编码器输入的是中文ids，因为是预测不是训练所以解码器刚开始输入的是（N,1）的sos的，因为后面
的输出是B，L，vocab_size三维向量，所以它也要是二维的要对齐
但是预测出来的ids，就取最后一列，这就会导致取出来的是个一维的，要对他进行升维然后加上前面的输入
这样一次次的把一批数据全部预测出来，预测出来的列表里面eos后面的id很多都没有用所以要对它进行截断
就需要一个 is_finished去找里里面的eos，找到的就直接对它从0开始截取，
'''
import torch
from config import *
from model import TranslationModel
from tokenizer import ZhTokenizer,EnTokenizer

#需要model和sos.id,还有eos.id这就需要tgt_tokenizer还有输入的中文ids，device
def predict_batch(model,inputs,tgt_tokenizer,device):
    #前向传播，编码器输出接收输入和准备好的src掩码，输出memory，
    model.eval()
    with torch.no_grad():
        inputs = inputs.to(device)
        scr_pad_mask = (inputs == model.src_padding_idx)
        memory = model.encode(inputs,scr_pad_mask)
        # 2.解码：自回归生成过程，先输出化一个N，1的向量，然后每次预测出一句话的token，取最后一个
        batch_size = inputs.size(0)
        #定义sos
        decoder_inputs = torch.full((batch_size,1),fill_value = tgt_tokenizer.sos_id).to(device)

        #逐步生成下一个token,并将生成的每一步结果保存到列表里，供最后一块转成英文
        generated_tensors = []

        #旗帜
        is_finished = torch.full(size=(batch_size,),fill_value=False).to(device)
        for i in range(MAX_SEQ_LEN):
            tgt_pad_mask = (decoder_inputs == model.tgt_padding_idx)
            tgt_mask = model.transformer.generate_square_subsequent_mask(decoder_inputs.size(1)).bool().to(device)
            decoder_outputs = model.decode(
                decoder_inputs,
                memory,
                tgt_pad_mask=tgt_pad_mask,
                memory_pad_mask=scr_pad_mask,
                tgt_mask=tgt_mask,
            )
            #这个decoder outputs是一个B,L,vocab size大小的向量，要通过贪心算法从中选择出来一个

            #贪心算法，得到这一批的下一个tokenid,把第一维的L直接弄掉，然后又对最后一维的vocab_size取最大
            #这样就会变成一维的了，没办法和之前sos直接相加，所以要升一维，keepdim = True
            next_token_ids = torch.argmax(decoder_outputs[:,-1],dim=-1,keepdim=True)

            #更新解码器输入，将新的token拼接在之前的序列后面
            decoder_inputs = torch.cat([decoder_inputs,next_token_ids],dim=-1)

            #保存到列表,还没有把sos保存进去，只保存到了有用id
            generated_tensors.append(next_token_ids)
            #这样循环的时候不知道什么时候结束，就需要一个旗帜用来判断是否需要结束
            #刚才是二维的，现在要和一维的is_finished比，又要降一维
            is_finished |= (next_token_ids.squeeze(-1) == tgt_tokenizer.eos_id)
            if is_finished.all():
                break
        #3.自回归生成结束，输出生成的句子，刚才生成的id都在generated_tensors
        #3.1把generated_tensors[[12],[13]]这样的拼接成tensor([12,13])
        generated_token_ids = torch.cat(generated_tensors,dim=-1)
        generated_list = generated_token_ids.tolist()
        #要对每句话进行截取准备输出句子了
        for i, sentence in enumerate(generated_list):
            if tgt_tokenizer.eos_id in sentence:
                eos_pos = sentence.index(tgt_tokenizer.eos_id)
                generated_list[i] = sentence[:eos_pos]
    return generated_list


#写预测主流程，在里面定义一次预测用到的东西,传入的文本会经过切词器进行切割处理成ids
def predict(text,model,src_tokenizer,tgt_tokenizer,device):
    #1.处理输入，处理成二维张量，先对文本进行encode变成ids,这个ids是个一维的
    ids = src_tokenizer.encode(text)
    #对ids再加一个[]进行升维，变成二维向量，对应批次和L
    inputs = torch.tensor([ids]).to(device)
    #2. 调用核心预测逻辑,result是二维列表
    result = predict_batch(model,inputs,tgt_tokenizer,device)

    #3.解码成英文，要对二维列表进行id2word操作，然后进行拼接
    return tgt_tokenizer.decode(result[0])
#构建一个主函数用来输入中文，转英文
def run_predict_app():
    #1.定义设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.创建分词器
    zh_tokenizer = ZhTokenizer.from_vocab(MODELS_DIR/ZH_VOCAB_FILE)
    en_tokenizer = EnTokenizer.from_vocab(MODELS_DIR/EN_VOCAB_FILE)
    #3.加载模型
    model = TranslationModel(
        zh_tokenizer.vocab_size,en_tokenizer.vocab_size,
        zh_tokenizer.pad_id,en_tokenizer.eos_id,
    ).to(device)
    state_dict = torch.load(MODELS_DIR/BEST_MODEL)
    model.load_state_dict(state_dict)
    print("模型加载成功")
    #4.运行应用程序
    print("欢迎使用中英文翻译模型！请输入中文，输入q或者quit退出")
    while True:
        user_input = input("中文： ")
        if user_input in["q","quit"]:
            print("欢迎下次使用")
            break
        if user_input.strip() == "":
            print("请输入有效的内容..")
            continue
        #核心预测逻辑
        result = predict(user_input, model, zh_tokenizer, en_tokenizer, device)
        print("英文：",result)

if __name__ == "__main__":
    run_predict_app()