import time
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

from sklearn.metrics import accuracy_score , f1_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoModel , BertForSequenceClassification , AutoTokenizer , DataCollatorWithPadding

from configuration import config
from preprocess.dataset import   get_dataset


# class TrainingConfig:
#     """训练超参数"""
#     def __init__(self,lr = 5e-5,epochs=10,output_dir='/',log_dir):
#         self.lr = lr
#         self.epochs = epochs

@dataclass
class TrainingConfig:
    epochs: int = 10
    learning_rate: float = 5e-5
    batch_size: int = 16
    save_dir: str = './models'
    log_dir: str = "./logs"
    save_steps: int = 100

    early_stop_patience: int = 3
    early_stop_metric: str = 'loss'
    use_amp: bool = True


class Trainer:
    """训练类"""
    def __init__(self,device,
                 model,
                 valid_dataset,
                 collate_fn,
                 compute_metric,
                 train_dataset = None,
                 training_config = TrainingConfig()):
        # 设备
        self.device = device
        # 模型
        self.model = model.to(device)
        # 数据
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        # 数据整理器
        self.collate_fn = collate_fn
        # 优化器
        self.optimizer = torch.optim.Adam(model.parameters(),lr = training_config.learning_rate)
        # 计算评估指标
        self.compute_metric = compute_metric
        # 训练参数
        self.training_config = training_config

        # 全局step(训练的batch数)
        self.step = 0

        # tensorboard
        self.writer = SummaryWriter(str(Path(training_config.log_dir) / time.strftime('%Y-%m-%d_%H-%M-%S')))

        # 最小score
        self.best_score = -float('inf')
        # 早停计数
        self.early_stop_count = 0

        # amp
        self.scaler = torch.amp.GradScaler(
            device='cuda', enabled=training_config.use_amp and device.type == 'cuda',
        )

    def _get_dataloader( self ,dataset):
        dataset.set_format(type = 'torch')
        generator = torch.Generator()
        generator.manual_seed(42)
        return DataLoader(dataset,
                          batch_size=self.training_config.batch_size,
                          shuffle=True,
                          collate_fn=self.collate_fn,
                          generator=generator)


    def train( self ):
        """训练"""
        # 加载检查点
        self._load_checkpoint()
        current_step = 0
        dataloader = self._get_dataloader(self.train_dataset)
        steps_per_epoch = len(dataloader)
        for epoch in range(1,1+self.training_config.epochs):
            for batch_index, inputs in enumerate(tqdm(dataloader, desc=f'Epoch:{epoch}'), start=1):
                current_step += 1
                if current_step <= self.step:
                    continue
                self.step += 1
                loss = self._train_one_step(inputs)
                last_batch = epoch == self.training_config.epochs and batch_index == steps_per_epoch
                if self.step % self.training_config.save_steps == 0 or last_batch:
                    tqdm.write(f'Epoch;{epoch},Loss:{loss},Step:{self.step}')
                    self.writer.add_scalar('LOSS',loss,self.step)


                    # 早停
                    ## 1、拿到验证集评估指标
                    metrics = self.evaluate()

                    # Evaluation : loss:0.12 | accuracy:0.9 | f1:0.88
                    metrics_str = ' | '.join([f'{k}:{v:.4f}' for k,v in metrics.items()])
                    tqdm.write(f'Evaluation: {metrics_str}')


                    ## 2、根据评估指标判断是否做早停
                    if self._should_stop(metrics):
                        tqdm.write('早停')
                        return

                    # 保存检查点
                    self._save_checkpoint()

                    # # 判断是否保存模型
                    # if loss < self.best_loss:
                    #     tqdm.write('保存模型')
                    #     self.best_loss = loss
                    #     model.save_pretrained(self.training_config.save_dir)


    def _train_one_step ( self,inputs ) :
        self.model.train()
        inputs = {k:v.to(self.device) for k,v in inputs.items()}

        # 前向传播
        with torch.amp.autocast(device_type=self.device.type,
                                dtype = torch.float16,
                                enabled=self.scaler.is_enabled()):
            outputs = self.model(**inputs)
            loss  = outputs.loss # outputs.logits

        # 反向传播
        self.scaler.scale(loss).backward()
        # 更新参数
        self.scaler.step(self.optimizer)
        # 更新缩放系数
        self.scaler.update()
        # 梯度清零
        self.optimizer.zero_grad()

        return loss.item()

    def evaluate ( self ) ->dict:
        """验证评估"""
        self.model.eval()

        total_loss = 0
        all_predictions = []
        all_labels = []

        dataloader = self._get_dataloader(self.valid_dataset)
        for inputs in tqdm(dataloader,desc = 'Evaluation'):
            inputs = {k:v.to(self.device) for k,v in inputs.items()}
            with torch.no_grad():
                # 前向传播
                outputs = self.model(**inputs)

            loss = outputs.loss
            total_loss += loss.item()


            # 预测值
            logits = outputs.logits
            predictions = torch.argmax(logits,dim=-1)
            all_predictions.extend(predictions.tolist())

            # 真实值
            labels = inputs['labels']
            all_labels.extend(labels.tolist())

        # 验证集平均loss
        loss = total_loss / len ( dataloader )
        metrics = self.compute_metric(all_predictions,all_labels)

        return {'loss':loss,**metrics}



    def _should_stop ( self , metrics )->bool :
        """早停判断"""
        metric = metrics[self.training_config.early_stop_metric]
        score = -metric if self.training_config.early_stop_metric == 'loss' else metric
        if score > self.best_score:
            tqdm.write("保存模型")
            save_dir = Path(self.training_config.save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            best_dir = Path(tempfile.mkdtemp(prefix='best_model_', dir=save_dir))
            self.model.save_pretrained(best_dir)
            best_file = save_dir / 'best_model_path.txt'
            temporary_file = save_dir / 'best_model_path.tmp'
            temporary_file.write_text(best_dir.name, encoding='utf-8')
            temporary_file.replace(best_file)
            self.early_stop_count = 0
            self.best_score = score
            return False
        else:
            self.early_stop_count += 1
            if self.early_stop_count <= self.training_config.early_stop_patience:
                return False
            else:
                return True

    def _save_checkpoint ( self ) :
        """
        保存检查点

        1、模型权重参数
        2、step
        3、优化器状态
        4、缩放因子
        5、最优分数
        6、早停计数

        """
        checkpoint = {
            "model":self.model.state_dict(),
            'step':self.step,
            'optimizer':self.optimizer.state_dict(),
            'scaler':self.scaler.state_dict(),
            'best_score':self.best_score,
            'counter':self.early_stop_count
        }
        path = Path(self.training_config.save_dir) / 'checkpoint' / 'checkpoint.pt'
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix('.tmp')
        with temporary_path.open('wb') as checkpoint_file:
            torch.save(checkpoint, checkpoint_file)
        temporary_path.replace(path)

    def _load_checkpoint ( self ) :
        path =Path(self.training_config.save_dir)/'checkpoint'/'checkpoint.pt'
        if path.exists():
            tqdm.write('发现检查点，继续训练')
            with path.open('rb') as checkpoint_file:
                checkpoint = torch.load(checkpoint_file, map_location='cpu')

            self.model.load_state_dict(checkpoint['model'])
            self.step = checkpoint['step']
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            if checkpoint['scaler']:
                self.scaler.load_state_dict(checkpoint['scaler'])
            self.best_score = checkpoint['best_score']
            self.early_stop_count = checkpoint['counter']
        else:
            tqdm.write('没有检查点，重新开始训练')


def train():
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # all_labels
    with open(config.SAVE_MODELS_DIR/'labels.txt','r',encoding='utf-8') as f:
        all_labels = f.read().splitlines()
    # print(all_labels)

    id2label = {index:label for index,label in enumerate(all_labels)}
    label2id = {label:index for index ,label in enumerate(all_labels)}

    # 模型
    model = BertForSequenceClassification.from_pretrained(config.PRETRAINED_DIR/'bert-base-chinese',
                                                          num_labels = len(all_labels),
                                                          id2label = id2label,
                                                          label2id = label2id)

    # model.save_pretrained(config.SAVE_MODELS_DIR)

    # 分词器
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_DIR/'bert-base-chinese')

    # 数据
    train_dataset = get_dataset('train').select(range(1000))
    valid_dataset = get_dataset('valid').select(range(200))

    collate_fn = DataCollatorWithPadding(tokenizer,padding=True,return_tensors='pt')

    # 评估指标计算
    def compute_metric(predictions,labels)->dict:# {accuracy:0.9,f1:0.88}
        accuracy = accuracy_score(labels,predictions)
        f1 = f1_score(labels,predictions,average = 'weighted')
        return {'accuracy':accuracy,'f1':f1}


    # 超参数
    training_config = TrainingConfig(
        epochs=10,
        early_stop_patience=10,
        save_dir=config.SAVE_MODELS_DIR,
        log_dir=config.LOGS_DIR,
    )

    trainer = Trainer(device=device,
                      model=model,
                      train_dataset=train_dataset,
                      valid_dataset=valid_dataset,
                      collate_fn = collate_fn,
                      compute_metric=compute_metric,
                      training_config =training_config)

    try:
        trainer.train()
    finally:
        trainer.writer.close()

if __name__ == '__main__':
    train()
