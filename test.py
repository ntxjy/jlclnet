import numpy as np
from utils.folders import EHNDFolder, LIEQFolder, LEISDFolder, LOLFolder
from scipy import stats
import keras
import os
import scipy.io as scio
from utils.dataloader import Datagenerator
from keras.preprocessing.image import ImageDataGenerator

def corr_compute(patchscore_s, patchscore_o, test_patch_num):

    pred_scores = np.mean(np.reshape(np.array(patchscore_o), (-1, test_patch_num)), axis=1)
    gt_scores = np.mean(np.reshape(np.array(patchscore_s), (-1, test_patch_num)), axis=1)

    srocc = stats.spearmanr(pred_scores, gt_scores)[0]
    srocc = round(srocc, 4)
    plcc = stats.pearsonr(gt_scores, pred_scores)[0]
    plcc = round(plcc, 4)
    rmse = np.sqrt(((gt_scores - pred_scores) ** 2).mean())
    rmse = round(rmse, 4)
    return srocc, plcc, rmse