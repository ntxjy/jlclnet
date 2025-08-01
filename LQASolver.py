import numpy as np
from model.JLC_LRQA import dual_complex_model
from utils.folders import EHNDFolder, LIEQFolder, LEISDFolder, LOLFolder
import tensorflow as tf
import keras
import os
from keras.optimizers import Adam
from keras import callbacks
from keras.callbacks import LearningRateScheduler, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import keras.backend as K
from utils.dataloader import Datagenerator
from keras.preprocessing.image import ImageDataGenerator
from test import corr_compute

class LossHistory(callbacks.Callback):
    def __init__(self):
        self.losses = []
        self.val_losses = []
        self.metrics = []
        self.val_metrics = []

    def on_epoch_end(self, epoch, logs={}):
        self.losses.append(logs.get('loss'))  
        self.val_losses.append(logs.get('val_loss'))
        self.metrics.append(logs.get('evaluate_metric'))
        self.val_metrics.append(logs.get('val_evaluate_metric'))

def img_normalization(img):

    img = img.astype('float32') 
    img[..., 0] /= 100.0
    img[..., 1] = (img[..., 1] + 128.0) / 255.0
    img[..., 2] = (img[..., 2] + 128.0) / 255.0
    img -= np.mean(img, axis=0)
    img /= np.std(img, axis=0)

    return img

def evaluate_metric(y_true, y_pred):
    data = K.mean((y_true - y_pred) ** 2)
    rmse = K.sqrt(data)
    return rmse

def LQASolver(root, config, train_index, test_index):
    dataset = config.dataset
    lr = config.lr
    decay = config.weight_decay
    momentum = config.momentum
    batch_size = config.batch_size
    epochs = config.epochs
    initialEpoch = 0
    patch_num = 14
    if dataset == 'LOL' :
        patch_num = 12

    if dataset == 'EHND':
        EHNDFolder(root, train_index, patch_num, 0)
        EHNDFolder(root, test_index, patch_num, 1)
    elif dataset == 'LIEQ':
        LIEQFolder(root, train_index, patch_num, 0)
        LIEQFolder(root, test_index, patch_num, 1)
    elif dataset == 'LEISD':
        LEISDFolder(root, train_index, patch_num, 0)
        LEISDFolder(root, test_index, patch_num, 1)
    elif dataset == 'LOL':
        LOLFolder(root, train_index, patch_num, 0)
        LOLFolder(root, test_index, patch_num, 1)


    print('********Data loading is ready!!!********')

    root = './data/' + dataset + '_train.npz'
    loaded_archive = np.load(root)
    train_data = loaded_archive['array1']
    RGB_train = img_normalization(train_data)
    train_label = loaded_archive['array2']
    train_generator = Datagenerator(RGB_train, train_label, batch_size, shuffle=True)

    root_test = './data/' + dataset + '_test.npz'
    loaded_archive1 = np.load(root_test)
    test_data = loaded_archive1['array1']
    RGB_test = img_normalization(test_data)
    test_label = loaded_archive1['array2']
    val_generator = Datagenerator(RGB_test, test_label, batch_size, shuffle=False)

  
    model = dual_complex_model()
    ada = Adam(lr=lr)
    model.compile(optimizer=ada, loss='mae', metrics=[evaluate_metric])
    history = LossHistory()
    filepath = './tmp/' + dataset + '_weights.hdf5' 
    checkpointer = ModelCheckpoint(filepath=filepath, monitor='val_loss', verbose=1, save_best_only=True,
                                   save_weights_only=True)

    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, min_lr=2e-7, patience=5, verbose=1)
    stop_set = EarlyStopping(monitor='val_loss', patience=10)
    callback_lists = []
    callback_lists += [reduce_lr]
    callback_lists += [stop_set]
    callback_lists += [history]
    callback_lists += [checkpointer]
    model.fit_generator(generator=train_generator,
                        steps_per_epoch=len(train_generator),
                        epochs=epochs,
                        validation_data=val_generator,
                        validation_steps=len(val_generator),
                        callbacks=callback_lists)

  
    model.load_weights(filepath)
    prediction = model.predict(RGB_test)
    srocc, plcc, rmse = corr_compute(test_label, prediction, patch_num)

    return srocc, plcc, rmse





