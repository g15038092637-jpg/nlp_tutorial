'''
分词器
'''
#先创建基类分词器，然后在有中英文分词器，基类分词器先建立词表，然后根据词表建立分词器
#有了分词器然后就有了word2id，id2word，最后弄encode编码把文本变成id序列给embedding用
from nltk import TreebankWordTokenizer, TreebankWordDetokenizer
from config import *

class BaseTokenizer:
    def __init__(self,vocab_list):
        #创建id2word,word2id,还有特殊token的id
        self.vocab_size = len(vocab_list)
        self.id2word = vocab_list
        self.word2id = {word:idx for idx,word in enumerate(self.id2word)}
        #记录特殊token的id
        self.unk_id = self.word2id[UNK_TOKEN]
        self.pad_id = self.word2id[PAD_TOKEN]
        self.sos_id = self.word2id[SOS_TOKEN]
        self.eos_id = self.word2id[EOS_TOKEN]

    #创建词表，把输入的句子进行分词，这个是基类类方法，中文英文到时候都可以用
    @classmethod
    def build_tokenizer(cls,sentences,vocab_file):
        #设置一个元组保证词唯一
        vocab_set = set()
        #对句子进行分词,然后建立词表
        for sentence in sentences:
            tokens = cls.tokenize(sentence)
            vocab_set.update(tokens)
        #在词表里加入特殊token
        vocal_list = [PAD_TOKEN,UNK_TOKEN,SOS_TOKEN,EOS_TOKEN] + list(vocab_set)
        with open(vocab_file,'w',encoding='utf-8') as f:
            f.write('\n'.join(vocal_list))
    #从写入的词表里把词表读出来弄成分词器列表
    @classmethod
    def from_vocab(cls,vocab_file):
        with open(vocab_file,'r',encoding='utf-8') as f:
            vocab_list = [line.rstrip("\r\n") for line in f]
        return cls(vocab_list)
    @classmethod
    def tokenize(self,text) ->list[str]:
        pass
    #给句子转成id
    def encode(self,text,mark = False) -> list:
        #先给句子分词
        tokens = self.tokenize(text)
        if mark:
            tokens = [SOS_TOKEN] + tokens + [EOS_TOKEN]
        ids = [self.word2id.get(token,self.unk_id) for token in tokens]
        return ids

#创建中文分词器，定义tokenize就行,把输入的句子转成切成id
class ZhTokenizer(BaseTokenizer):
    @classmethod
    def tokenize(self,text):
        return list(text)

#创建英文分词器
class EnTokenizer(BaseTokenizer):
    tokenizer = TreebankWordTokenizer()
    detokenizer = TreebankWordDetokenizer()
    @classmethod
    def tokenize(cls,text) ->list[str]:
        return cls.tokenizer.tokenize(text)

    #因为英语transformer最后输出的时候还要把id变成英语句子

    def decode(self,ids):
        #detokenizer是可以把分词器切分好的一个个token和到一块，但是还是需要
        #用到#id2word去把id变成word
        tokens = [self.id2word[id] for id in ids]
        return self.detokenizer.detokenize(tokens)


if __name__ == '__main__':
    # 创建分词器
    zh_tokenizer = ZhTokenizer.from_vocab(MODELS_DIR / ZH_VOCAB_FILE)
    en_tokenizer = EnTokenizer.from_vocab(MODELS_DIR / EN_VOCAB_FILE)

    print("中文词表大小：", zh_tokenizer.vocab_size)
    print("英文词表大小：", en_tokenizer.vocab_size)
    print(zh_tokenizer.eos_id)
    print(en_tokenizer.pad_id)

    text = "我爱自然语言处理。"

    ids = zh_tokenizer.encode(text)
    print(ids)

    text = "Hello world!"
    ids = en_tokenizer.encode(text, mark=True)
    print(ids)
