'''
    数据预处理
'''
'''
主要是把读入的原始数据进行fliter,然后处理labels,然后对简介进行分词弄成bert可以接收的样子
'''
from datasets import load_dataset,ClassLabel
from transformers import AutoTokenizer
from configuration import config

#没有接收输入
def process():
    '''数据预处理'''
    #1.先读入数据，是一个datasetdict类型
    dataset_dict = load_dataset('csv',data_files = {
        'train':str(config.RAW_DIR / 'train.txt'),
        'test': str(config.RAW_DIR / 'test.txt'),
        'valid': str(config.RAW_DIR / 'valid.txt'),
    },delimiter='\t')
    #这个dataset_dict现在是一个字典里面有三个train: Dataset({features: ['text', 'label'],
    #num_rows: 8000

    #2.对数据进行过滤
    dataset = dataset_dict.filter(lambda x : x['label'] is not None and x['text_a']is not None)

    #3.对标签进行映射
    #对标进行映射，eg：0->neg,1->pos，首先就是要知道标签的种类有多少个
    all_labels = sorted(set(dataset['train']['label']))
    dataset = dataset.cast_column('label', ClassLabel(names=all_labels))
    #把得到的标签保存一下
    config.SAVE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.SAVE_MODELS_DIR / 'labels.txt','w',encoding='utf-8') as f:
        f.write('\n'.join(all_labels))
    #4.对简介进行分词处理成可以直接输入的样子
    #先定义分词器，然后定义分词函数，再接着把分词函数加入到map里
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_DIR/'bert-base-chinese')
    def tokenize(batch):
        inputs = tokenizer(
            batch['text_a'], truncation=True, max_length=config.MAX_SEQ_LEN,
            return_token_type_ids=False,
        )
        inputs['labels'] = batch['label']
        return inputs

    #5.保存数据
    dataset = dataset.map(tokenize, batched=True, remove_columns=['label', 'text_a'])
    dataset.save_to_disk(str(config.PROCESSED_DATA_DIR))

if __name__ == '__main__':
    process()
