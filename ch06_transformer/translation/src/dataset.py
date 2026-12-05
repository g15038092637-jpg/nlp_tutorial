'''
数据集和数据加载器
'''
#定义数据集类，然后定义数据加载器，把数据集类传给数据加载器，数据加载器就能从里面读数据
#然后因为要求输入的长度都按最大长度来，应该把输入进行pad填充
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from config import *
from torch.nn.utils.rnn import pad_sequence #这个是用来填充的

class TranslationDataset(Dataset):
    #初始化，要读入对应的数据，因为里面是orient = record的一行一行的记录，所以也要有相应的措施
    def __init__(self,data_path):
        self.data = pd.read_json(data_path,orient='records',lines=True).to_dict('records')

    #获取数据集长度方便以后算多少batch
    def __len__(self):
        return len(self.data)
    #定义按下标获取元素的getitem方法，后面从trianloader里面取数据会用到
    def __getitem__(self, idx):
        #直接get会获得一个元组，但是要的是input和target要分开处理
        input = torch.tensor(self.data[idx]['zh'])
        target = torch.tensor(self.data[idx]['en'])
        return input,target

#定义对齐函数，这次传入的是一批数据，按一批数据里最长的进行pad
def collate_fn(batch):
    input_list = [item[0] for item in batch]
    target_list = [item[1] for item in batch]
    #按最大长度填充
    input_batch = pad_sequence(input_list,batch_first = True)
    target_batch = pad_sequence(target_list,batch_first = True)
    return input_batch,target_batch
#创建数据加载器，把弄好的数据加载进去
def get_dataloader(train = True):
    path = PROCESSED_DATA_DIR/(TRAIN_DATA_FILE if train else TEST_DATA_FILE)
    dataset = TranslationDataset(path)
    #创建加载器,数据返回进去，pad填充放进去，shuffle，还有batch放进去，这样数据加载器就知道每批次你放多少了
    dataloader = DataLoader(dataset,batch_size = BATCH_SIZE,shuffle=train, collate_fn=collate_fn)
    return dataloader

if __name__ == '__main__':
    dataset = TranslationDataset(PROCESSED_DATA_DIR/TRAIN_DATA_FILE)
    print(len(dataset))
    print(dataset[0])
    #创建加载器
    trainloader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)
    print(len(trainloader))

    for input,target in trainloader:
        print(input[0],target[0])
        break