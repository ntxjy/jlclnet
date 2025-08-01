
import numpy as np
import random
from LQASolver import LQASolver
import os
import argparse
import keras.backend.tensorflow_backend as KTF
import tensorflow as tf

os.environ["CUDA_VISIBLE_DEVICES"]="0"
config = tf.ConfigProto()
config.gpu_options.allow_growth=True  
sess = tf.Session(config=config)

KTF.set_session(sess)

def main(config):
    folder_path = {
        'EHND': '/home/customer/data/GTX/EHND/',
        'LIEQ': '/mnt/hdd1/data/guantuxin/LIEQ/',
        'LEISD': '/home/customer/data/GTX/LEISD/',
        'LOL': '/mnt/hdd1/data/guantuxin/LOL/',
    }

    img_num = {
        'EHND': list(range(0, 100)),
        'LIEQ': list(range(0, 100)),
        'LEISD': list(range(0, 255)),
        'LOL': list(range(0, 290)),
    }
    sel_num = img_num[config.dataset]

    srcc_all = np.zeros((1, config.train_test_num), dtype=np.float)
    plcc_all = np.zeros((1, config.train_test_num), dtype=np.float)
    rmse_all = np.zeros((1, config.train_test_num), dtype=np.float)

    print('Training and testing on %s dataset for %d rounds...' % (config.dataset, config.train_test_num))
    for i in range(config.train_test_num):
        print('Round %d' % (i+1))
        # Randomly select 80% images for training and the rest for testing
        random.shuffle(sel_num)
        train_index = sel_num[0:int(round(0.8 * len(sel_num)))]
        test_index = sel_num[int(round(0.8 * len(sel_num))):len(sel_num)]

        best_srcc, best_plcc, best_rmse = LQASolver(folder_path[config.dataset], config, train_index, test_index)
        srcc_all[0][i] = best_srcc
        plcc_all[0][i] = best_plcc
        rmse_all[0][i] = best_rmse
        print('SRCC %4.4f,\tPLCC %4.4f,\tRMSE %4.4f' % (best_srcc, best_plcc, best_rmse))

    srcc_med = np.median(srcc_all)
    plcc_med = np.median(plcc_all)
    rmse_med = np.median(rmse_all)
    print(srcc_all)
    print(plcc_all)
    print(rmse_all)
    print('Testing median SRCC %4.4f,\tmedian PLCC %4.4f,\tmedian RMSE %4.4f' % (srcc_med, plcc_med, rmse_med))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', dest='dataset', type=str, default='LIEQ',
                        help='Support datasets: EHND|LIEQ|LEISD|LOL')
    parser.add_argument('--lr', dest='lr', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--weight_decay', dest='weight_decay', type=float, default=2e-3, help='Weight decay')
    parser.add_argument('--momentum', dest='momentum', type=float, default=0.9,
                        help='Momentum for quality assessment network')
    parser.add_argument('--batch_size', dest='batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', dest='epochs', type=int, default=100, help='Epochs for training')
    parser.add_argument('--train_test_num', dest='train_test_num', type=int, default=10, help='Train-test times')

    config = parser.parse_args()

    main(config)
