'''
配置文件
'''
#目录名
from pathlib import Path
ROOT_DIR = Path(__file__).parent.parent #项目根目录
DATA_DIR = ROOT_DIR / 'data'            #数据目录，下面还有原始数据集和处理后的数据集
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
LOGS_DIR = ROOT_DIR / 'logs'
MODELS_DIR = ROOT_DIR / 'models'
#文件名
#一个原数据，两个词表文件，一个训练，一个测试文件，一个模型文件
RAW_DATA_FILE = 'cmn.txt'
ZH_VOCAB_FILE = 'zh_vocab.txt'
EN_VOCAB_FILE = 'en_vocab.txt'
TRAIN_DATA_FILE = 'train.jsonl'
TEST_DATA_FILE = 'test.jsonl'
BEST_MODEL = 'best_model.pt'

#特殊token
UNK_TOKEN = '<unk>'
PAD_TOKEN = '<pad>'
SOS_TOKEN = '<sos>'
EOS_TOKEN = '<eos>'
#超参数有batch,学习率，最大长度，训练轮数
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_SEQ_LEN = 128
EPOCHS = 50
#结构超参数有，dim model，注意力头数，编码器解码器层数
DIM_MODEL = 128
NUM_HEADS = 4
NUM_ENCODER_LAYERS = 2
NUM_DECODER_LAYERS = 2
