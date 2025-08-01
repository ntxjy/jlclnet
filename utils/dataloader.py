import keras
from keras.utils import Sequence
import numpy as np
import os
import random
import math

class Datagenerator(Sequence):
    def __init__(self, data, label, batch_size, shuffle=True):
        self.data = data
        self.scores = label
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indexes = np.arange(len(self.scores))
        self.on_epoch_end()

    def __len__(self):
        # 计算每一个epoch的迭代次数
        return int(np.ceil(len(self.scores) / float(self.batch_size)))

    def __getitem__(self, idx):
        # 生成batch_size个索引
        indexes = self.indexes[idx * self.batch_size:(idx + 1) * self.batch_size]

        # 根据索引获取数据和标签
        batch_data = [self.data[k] for k in indexes]
        batch_score = [self.scores[k] for k in indexes]

        return np.array(batch_data), np.array(batch_score).astype(np.float32)

    def on_epoch_end(self):
        # 在每一次epoch结束是否需要进行一次随机，重新随机一下index
        self.indexes = np.arange(len(self.data))
        if self.shuffle == True:
            np.random.shuffle(self.indexes)
