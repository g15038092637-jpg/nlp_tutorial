'''
配置参数
'''
from pathlib import Path

#目录名,data，logs，model，原始数据，处理过后的数据
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
LOG_DIR = ROOT_DIR / 'logs'
MODEL_DIR = ROOT_DIR / 'models'

#文件名
RAW_DATA_FILE = 'online_shopping_10_cats.csv'
TRAIN_DATA_FILE = 'train'
TEST_DATA_FILE = 'test'

BEST_MODEL = 'best_model.pt'
MODEL_NAME = 'google-bert/bert-base-chinese'

#一些训练超参数,一批多少数据，轮数，学习率，最长长度，TEST_SIZE
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 1e-5
MAX_SEQ_LEN = 128
TEST_SIZE = 0.2
