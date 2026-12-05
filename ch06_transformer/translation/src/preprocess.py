'''
数据预处理
'''
import numpy as np
#把原始数据只读英语和中文列，然后在清洗存在空白字段的行
#最后把训练的文本全部转成id，等用到的时候可以直接输入给embedding层
import pandas as pd
from sklearn.model_selection import train_test_split
from config import *
from tokenizer import ZhTokenizer,EnTokenizer

#先读入原数据
def preprocess():
    print("开始数据预处理...")
    df = pd.read_csv(
        RAW_DATA_DIR/RAW_DATA_FILE,
        sep = '\t',
        header=None,
        usecols=[0,1],
        names = ['en','zh'],
        encoding = 'utf-8',
                     )
    #清洗带空白字段的数据
    cols = ['en','zh']
    df[cols] = df[cols].replace(r'^\s*$', np.nan, regex=True)
    df = df.dropna()
    #清洗完数据划分训练集和测试机，用train_test_split
    train_df,test_df = train_test_split(df,test_size = 0.2)
    #基于训练集构建词表和分词器,传入词表保存在那
    #先创建两个词表
    ZhTokenizer.build_tokenizer(train_df['zh'].tolist(),MODELS_DIR/ZH_VOCAB_FILE)
    EnTokenizer.build_tokenizer(train_df['en'].tolist(),MODELS_DIR/EN_VOCAB_FILE)
    #创建两个分词器
    zh_tokenizer = ZhTokenizer.from_vocab(MODELS_DIR/ZH_VOCAB_FILE)
    en_tokenizer = EnTokenizer.from_vocab(MODELS_DIR/EN_VOCAB_FILE)
    #编码，对训练集，测试集数据id化
    #先创建编码,对输入的文本进行编码
    zh_encode =lambda text: zh_tokenizer.encode(text)
    en_encode = lambda text: en_tokenizer.encode(text, mark=True)
    train_df['zh'] = train_df['zh'].apply(zh_encode)
    train_df['en'] = train_df['en'].apply(en_encode)
    test_df['zh'] = test_df['zh'].apply(zh_encode)
    test_df['en'] = test_df['en'].apply(en_encode)
    #df的en，zh两行已经转成id了,把train_df,test_df存到train_data_file下
    #保存jsonl文件
    train_df.to_json(PROCESSED_DATA_DIR/TRAIN_DATA_FILE,orient='records',lines = True)
    test_df.to_json(PROCESSED_DATA_DIR/TEST_DATA_FILE,orient='records',lines = True)

    print("数据预处理完成")
    return train_df

if __name__ == '__main__':
    train_df = preprocess()
    print(train_df.head())