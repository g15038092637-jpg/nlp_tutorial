'''
数据预处理
'''
'''
先读出原数据，然后进行remove_column，fliter,划分数据集dataset.train_test_split划分数据集
记得要先加上ClassLable('lable',name =['neg','pos'] )，stratify_by_column = 'label'
创建分词器，然后就是编码，把读进来的一批数据取它的revier进行分词，会得到inputs 里面有一个大
字典，里面有input_ids,token_type_ids,attention_mask,最后给它加上labels = batch的label
'''
from config import *
from transformers import AutoTokenizer
from datasets import load_dataset,ClassLabel

def preprocess():
    print("开始数据预处理")
    #1.读取原始数据
    dataset = load_dataset('csv',data_files = RAW_DATA_DIR/RAW_DATA_FILE)['train']
    #2. 进行remove，fliter
    dataset = dataset.remove_columns(['cat'])
    dataset = dataset.filter(lambda x : x['review']is not None)

    #3.创建dataloader,为了划分数据集更加安全，先对label做映射,进行划分
    dataset = dataset.cast_column('label',ClassLabel(names=['neg','pos']))
    dataset_dict = dataset.train_test_split(test_size = TEST_SIZE,stratify_by_column='label')
    print(dataset_dict)
    #数据分好了，准备切分器准备切分
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def encoder(batch):
        #encoder是为了把输入的batch数据的revier转成bert能接收的输入
        inputs = tokenizer(batch['review'],padding = 'max_length',max_length=MAX_SEQ_LEN,truncation=True,return_tensors = 'pt')
        #添加标签，labels标签
        inputs['labels'] = batch['label']
        return inputs
    dataset_dict = dataset_dict.map(encoder,batched = True,batch_size = BATCH_SIZE,remove_columns = ['labels','label'])
    #6. 保存
    dataset_dict.save_to_disk(PROCESSED_DATA_DIR)

    print("数据预处理完成")