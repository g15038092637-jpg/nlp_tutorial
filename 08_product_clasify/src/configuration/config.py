'''
    配置文件
'''
from pathlib import Path

#路径名
ROOT_DIR = Path(__file__).resolve().parent.parent.parent

#源目录文件
RAW_DIR = ROOT_DIR / 'data'/'raw'
#预处理之后的数据文件
PROCESSED_DATA_DIR = ROOT_DIR /'data'/'processed'
#日志文件
LOGS_DIR = ROOT_DIR / 'logs'
#保存训练好后的模型文件
SAVE_MODELS_DIR = ROOT_DIR / 'models'
#预训练模型
PRETRAINED_DIR = ROOT_DIR / 'pretrained'
#
MAX_SEQ_LEN = 128


def get_saved_model_dir():
    """找到训练保存的最佳模型目录。"""
    best_file = SAVE_MODELS_DIR / 'best_model_path.txt'
    if best_file.exists():
        model_dir = SAVE_MODELS_DIR / best_file.read_text(encoding='utf-8').strip()
        if not (model_dir / 'model.safetensors').is_file():
            raise FileNotFoundError(f'找不到最佳模型文件：{model_dir}')
        return model_dir
    return SAVE_MODELS_DIR
