import random
from PIL import Image
import os
import os.path
import scipy.io
import numpy as np
import cv2

def EHNDFolder(root, index, patch_num, test_phase):

    nightpath = os.path.join(root, 'night_img') 
    nightname = getFileName(nightpath, '.jpg')  

    txtpath = os.path.join(root, 'EHND_label.txt')
    fh = open(txtpath, 'r')
    enight_names = []
    target = []
    nightnames_all = []
    for line in fh:
        line = line.split('\n')
        words = line[0].split()
        enight_names.append((words[1]))
        target.append(words[2])
        nightnames_all.append((words[0]))

    labels = np.array(target).astype(np.float32)
    nightnames_all = np.array(nightnames_all)

    RGB_sample = [] 
    score = [] 

    for i, item in enumerate(index):
        train_sel = (nightname[index[i]] == nightnames_all)
        train_sel = np.where(train_sel == True)
        train_sel = train_sel[0].tolist()
        for j, item in enumerate(train_sel):
            for aug in range(patch_num):
                if test_phase == 0:  
                   data, data_aug = img_processing_EHND_cv(os.path.join(root, 'enhance_img'), enight_names[item], test_phase)
                   RGB_sample.append(data)
                   score.append(labels[item])
                   RGB_sample.append(data_aug)
                   score.append(labels[item])
                else:
                   data = img_processing_EHND_cv(os.path.join(root, 'enhance_img'), enight_names[item], test_phase)
                   RGB_sample.append(data)
                   score.append(labels[item])

    RGB_sample = np.array(RGB_sample)
    score = np.array(score)

    if test_phase == 0:
        np.savez('./data/EHND_train.npz', array1=RGB_sample, array2=score)
    else:
        np.savez('./data/EHND_test.npz', array1=RGB_sample, array2=score)

def LIEQFolder(root, index, patch_num, test_phase):

    nightpath = os.path.join(root, 'LowLight')
    nightname = getFileName(nightpath, '.png')

    txtpath = os.path.join(root, 'LIEQ_label.txt')
    fh = open(txtpath, 'r')
    enight_names = []
    target = []
    nightnames_all = []
    for line in fh:
        line = line.split('\n')
        words = line[0].split()
        enight_names.append((words[1]))
        target.append(words[2])
        nightnames_all.append((words[0]))

    labels = np.array(target).astype(np.float32)
    nightnames_all = np.array(nightnames_all)

    RGB_sample = []  
    score = []  

    for i, item in enumerate(index):
        train_sel = (nightname[index[i]] == nightnames_all)
        train_sel = np.where(train_sel == True)
        train_sel = train_sel[0].tolist()
        for j, item in enumerate(train_sel):
            for aug in range(patch_num):
                if test_phase == 0:
                   data, data_aug = img_processing_cv(os.path.join(root, 'Enhancement'), enight_names[item], test_phase)
                   RGB_sample.append(data)
                   score.append(labels[item])
                   RGB_sample.append(data_aug)
                   score.append(labels[item])
                else:
                   data = img_processing_cv(os.path.join(root, 'Enhancement'), enight_names[item], test_phase)
                   RGB_sample.append(data)
                   score.append(labels[item])

    RGB_sample = np.array(RGB_sample)
    score = np.array(score)

    if test_phase == 0:
       np.savez('./data/LIEQ_train.npz', array1=RGB_sample, array2=score)
    else:
       np.savez('./data/LIEQ_test.npz', array1=RGB_sample, array2=score)

def LEISDFolder(root, index, patch_num, test_phase):

    nightpath = os.path.join(root, 'refimgs')
    nightname = getFileName(nightpath, '.png')

    txtpath = os.path.join(root, 'LEISD_label.txt')
    fh = open(txtpath, 'r')
    enight_names = []
    target = []
    nightnames_all = []
    for line in fh:
        line = line.split('\n')
        words = line[0].split()
        words1 = words[1].split('\\')
        enight_names.append((words1[0] + '/' + words1[-1]))
        target.append(words[2])
        nightnames_all.append((words[0]))

    labels = np.array(target).astype(np.float32)
    nightnames_all = np.array(nightnames_all)

    RGB_sample = []  
    score = []  

    for i, item in enumerate(index):
        train_sel = (nightname[index[i]] == nightnames_all)
        train_sel = np.where(train_sel == True)
        train_sel = train_sel[0].tolist()
        for j, item in enumerate(train_sel):
            for aug in range(patch_num):
                if test_phase == 0:
                   data, data_aug = img_processing_cv(root, enight_names[item], test_phase)
                   RGB_sample.append(data)
                   score.append(labels[item])
                   RGB_sample.append(data_aug)
                   score.append(labels[item])
                else:
                   data = img_processing_cv(root, enight_names[item], test_phase)
                   RGB_sample.append(data)
                   score.append(labels[item])

    RGB_sample = np.array(RGB_sample)
    score = np.array(score)

    if test_phase == 0:
        np.savez('./data/LEISD_train.npz', array1=RGB_sample, array2=score)
    else:
        np.savez('./data/LEISD_test.npz', array1=RGB_sample, array2=score)

def LOLFolder(root, index, patch_num, test_phase):

    nightpath = os.path.join(root, 'lowlight')
    nightname = getFileName(nightpath, '.png')

    txtpath = os.path.join(root, 'LOL_label.txt')
    fh = open(txtpath, 'r')
    enight_names = []
    target = []
    nightnames_all = []
    for line in fh:
        line = line.split('\n')
        words = line[0].split()
        enight_names.append((words[4]))
        target.append(words[5])
        nightnames_all.append((words[3]))

    labels = np.array(target).astype(np.float32)
    nightnames_all = np.array(nightnames_all)

    RGB_sample = []  
    score = []  

    for i, item in enumerate(index):
        train_sel = (nightname[index[i]] == nightnames_all)
        train_sel = np.where(train_sel == True)
        train_sel = train_sel[0].tolist()
        for j, item in enumerate(train_sel):
            for aug in range(patch_num):
                if test_phase == 0:
                   data, data_aug = img_processing_cv(os.path.join(root, 'enhancement_dl'), enight_names[item], test_phase)
                   RGB_sample.append(data)
                   score.append(labels[item])
                   RGB_sample.append(data_aug)
                   score.append(labels[item])
                else:
                   data = img_processing_cv(os.path.join(root, 'enhancement_dl'), enight_names[item], test_phase)
                   RGB_sample.append(data)
                   score.append(labels[item])

    RGB_sample = np.array(RGB_sample)
    score = np.array(score)

    if test_phase == 0:
        np.savez('./data/LOL_train.npz', array1=RGB_sample, array2=score)
    else:
        np.savez('./data/LOL_test.npz', array1=RGB_sample, array2=score)

def getFileName(path, suffix):
    filename = []
    f_list = os.listdir(path)
    for i in f_list:
        if os.path.splitext(i)[1] == suffix:
            filename.append(i)
    return filename

def img_processing_EHND_cv(path, name, symbol):

    words = path.split('/')
    words1 = words[-1].split('_')
    if words1[0] == 'R1':
       img = pil_loader_cv(os.path.join(path, name))
    else:
       img = pil_loader_cv(os.path.join(path, name))
       img = cv2.resize(img, (512, 512))

 
    height, width = img.shape[:2]
    target_size = (224, 224) 

   
    x1 = np.random.randint(0, height - target_size[0])
    y1 = np.random.randint(0, width - target_size[1])

    
    x2 = x1 + target_size[0]
    y2 = y1 + target_size[1]

 
    cropped_image = img[x1:x2, y1:y2]

    if symbol == 0:   
       flip_direction = random.choice(["horizontal", "vertical"])
       if flip_direction == "horizontal":
          flipped_image = cv2.flip(cropped_image, 1)
       else:
          flipped_image = cv2.flip(cropped_image, -1)

    if symbol == 0: 
        return np.array(cropped_image), np.array(flipped_image)
    else:
        return np.array(cropped_image)

def img_processing_cv(path, name, symbol):

    img = pil_loader_cv(os.path.join(path, name))

    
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

    if symbol == 0:  
       flip_direction = random.choice(["horizontal", "vertical"])
       if flip_direction == "horizontal":
           flipped_image = cv2.flip(cropped_image, 1)
       else:
           flipped_image = cv2.flip(cropped_image, -1)

    if symbol == 0: 
       return np.array(cropped_image), np.array(flipped_image)
    else:
       return np.array(cropped_image)

def pil_loader_cv(path):

    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)

    return img
