'''
    数据加载器
'''
'''
先从上一步预处理好的文件里读取dataset,由于在预处理的时候没有pad，因为这个时候pad的话会按最大长度
填充就会导致词表里有很多都是填充的字符太占存储空间，所以就在DataLoader里面进行填充，
用DataCollatorWithPadding方法，随便预处理已经把数据处理好了，但是填充的时候需要用到pad id所以
还需要导入tokenizer分词器,由于是动态给数据进行填充，所以就用的是torch下的Dataloader
'''
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding,AutoTokenizer
from configuration import config

#后面不清楚是训练集，测试机，要传入一个type
def get_dataset(type = 'train'):
    path = str(config.PROCESSED_DATA_DIR/type)
    return load_from_disk(path)

#获取dataloader
def get_dataloader(tokenizer,type = 'train'):
    dataset = get_dataset(type)
    dataset.set_format(type = 'torch')
    #定义collate_fn函数
    collate_fn = DataCollatorWithPadding(
        tokenizer=tokenizer,
        padding=True,
        return_tensors='pt'
    )
    return DataLoader(
        dataset=dataset,
        batch_size=16,
        collate_fn=collate_fn,
    )

