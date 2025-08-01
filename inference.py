import numpy as np
from model.JLC_LRQA import dual_complex_model
from scipy import stats
import keras
import os
import keras.backend as K
import scipy.io
import cv2
import time
import keras.backend.tensorflow_backend as KTF
import tensorflow as tf

os.environ["CUDA_VISIBLE_DEVICES"]="0"
config = tf.ConfigProto()
config.gpu_options.allow_growth=True  
sess = tf.Session(config=config)

KTF.set_session(sess)

def img_normalization(img):
    img = img.astype('float32') 
    img[..., 0] /= 100.0
    img[..., 1] = (img[..., 1] + 128.0) / 255.0
    img[..., 2] = (img[..., 2] + 128.0) / 255.0
    img -= np.mean(img, axis=0)
    img /= np.std(img, axis=0)
    return img

def img_crop(path):

    img = pil_loader(path)
    height, width = img.shape[:2]
    target_size = (224, 224)

    pad_h = max(target_size[0] - height, 0)
    pad_w = max(target_size[1] - width, 0)
    if pad_h > 0 or pad_w > 0:
        img = cv2.copyMakeBorder(img, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=(0.0, 0.0, 0.0))
    else:
        img = img

    height, width = img.shape[:2]

 
    x1 = np.random.randint(0, height - target_size[0])
    y1 = np.random.randint(0, width - target_size[1])

   
    x2 = x1 + target_size[0]
    y2 = y1 + target_size[1]

   
    cropped_image = img[x1:x2, y1:y2]

    return np.array(cropped_image)

def pil_loader(path):

    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)

    return img

def getFileName(path, suffix):
    filename = []
    f_list = os.listdir(path)
    for i in f_list:
        if os.path.splitext(i)[1] == suffix:
            filename.append(os.path.join(path, i))
    return filename

def LRQA_inference_batch(imgs, model):

    RGB_test = np.array([img_normalization(img) for img in imgs])    
    predictions = model.predict(RGB_test, verbose=0)
    
    return np.mean(predictions)

if __name__ == '__main__':

    data = []
    patch_num = 14
    pscores = np.zeros((1000, 1), dtype=np.float)

    model = dual_complex_model()
    model.load_weights('./tmp/LIEQ_weights.hdf5')

    root = '/mnt/hdd1/data/guantuxin/LIEQ/Enhancement/'
    RGB_path_name = getFileName(root, '.png')

    for k in range(0, 1000):
        print(k)
        data = []
        for aug in range(patch_num):
            img = np.array(img_crop(RGB_path_name[k]))
            data.append(img)
        score = LRQA_inference_batch(data, model)
        pscores[k][0] = score


       


