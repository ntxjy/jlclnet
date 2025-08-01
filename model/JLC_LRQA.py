import numpy as np, tensorflow as tf, keras
from keras.models import Model
from keras.layers import Input, Add, Subtract, Reshape, Convolution2D, ReLU, Dropout, BatchNormalization, Concatenate, Activation, Dense, Layer, Lambda, GlobalAveragePooling2D, GlobalMaxPooling2D, Multiply, Dot, LeakyReLU, MaxPooling2D, UpSampling2D, Permute, PReLU, Softmax
from keras import backend as K
import complexnn
from complexnn.conv import ComplexConv2D
from complexnn.utils import GetReal, GetImag, GetAbs
from complexnn.bn import ComplexBatchNormalization
from complexnn.dense import ComplexDense
from dtcwt.tf.transform2d import Transform2d

count = 3

def channel_split(x):

    return tf.split(x, 3, axis=-1)

def sum_of_squares(tensors):

    return tf.sqrt(tf.reduce_sum(tf.stack(tensors, axis=0), axis=0))

class LayerNormalization(Layer):
    def __init__(self, eps=1e-6, **kwargs):
        super(LayerNormalization, self).__init__(**kwargs)
        self.eps = eps

    def build(self, input_shape):
        self.gamma = self.add_weight(name='gamma', shape=input_shape[-1:],
                                     initializer='ones', trainable=True)
        self.beta = self.add_weight(name='beta', shape=input_shape[-1:],
                                    initializer='zeros', trainable=True)
        super(LayerNormalization, self).build(input_shape)

    def call(self, inputs):
        mean = K.mean(inputs, axis=-1, keepdims=True)
        std = K.std(inputs, axis=-1, keepdims=True)
        outputs = (inputs - mean) / (std + self.eps)
        return self.gamma * outputs + self.beta

    def compute_output_shape(self, input_shape):
        return input_shape

class GlobalStdPooling2D(Layer):

    def __init__(self, **kwargs):
        (super(GlobalStdPooling2D, self).__init__)(**kwargs)

    def call(self, inputs):
        mean = K.mean(inputs, axis=(1, 2), keepdims=True)
        centered = inputs - mean
        variance = K.mean((K.square(centered)), axis=(1, 2), keepdims=True)
        std_dev = K.sqrt(variance + K.epsilon())
        return std_dev

    def compute_output_shape(self, input_shape):
        return (
         input_shape[0], 1, 1, input_shape[-1])

    def get_config(self):
        config = super(GlobalStdPooling2D, self).get_config()
        return config

class ChannelPooling(Layer):

    def __init__(self, axis=-1, *args, **kwargs):
        (super().__init__)(*args, **kwargs)
        self.axis = axis
        self.concat = Concatenate(axis=self.axis)

    def call(self, inputs):
        average_pooling = tf.expand_dims(tf.reduce_mean(inputs, axis=-1), axis=-1)
        max_pooling = tf.expand_dims(tf.reduce_max(inputs, axis=-1), axis=-1)
        return self.concat([average_pooling, max_pooling])

    def get_config(self):
        config = super().get_config()
        config.update({"axis": self.axis})


def Imag_get_rgb(I, filter_size, featmaps, stage, block, bnArgs):
    """Learn initial imaginary component for input."""
    O = BatchNormalization(**bnArgs)(I)
    #O = Activation("relu")(O)
    O = LeakyReLU(alpha=0.15)(O)
    O = Convolution2D(featmaps[0], filter_size,
                      padding="same",
                      kernel_initializer="he_normal",
                      use_bias=False)(O)

    O = BatchNormalization(**bnArgs)(O)
    #O = Activation("relu")(O)
    O = LeakyReLU(alpha=0.15)(O)
    O = Convolution2D(featmaps[1], filter_size,
                       padding="same",
                       kernel_initializer="he_normal",
                       use_bias=False)(O)

    return O

def chroma_map(input, input1):

    squared_tensor1 = Lambda((lambda x: K.square(x)))(input)
    squared_tensor2 = Lambda((lambda x: K.square(x)))(input1)
    out = Lambda(sum_of_squares)([squared_tensor1, squared_tensor2])

    return out

def res_group(input, channel):

    feat = res_block(input, channel)
    feat_1 = res_block(feat, channel)
    conv = ComplexConv2D(filters=channel, kernel_size=(3, 3), padding="same", kernel_initializer="complex",
                         init_criterion="he", use_bias=False)(feat_1)
    add = Add()([input, conv])

    return add

def rdb_group(input, high, high1, high2, channel):

    feat = RDBlocks(input, channel)
    feat_att = frequency_fuse(feat, high, high1, high2, channel)

    feat_1 = RDBlocks(feat_att, channel)
    feat_att1 = frequency_fuse(feat_1, high, high1, high2, channel)

    add = Add()([input, feat_att1])

    return add

def frequency_fuse(input, high, high1, high2, channel):

    high_cat = Concatenate(axis=-1)([GetReal()(high), GetReal()(high1), GetReal()(high2),
                                    GetImag()(high), GetImag()(high1), GetImag()(high2)])

    # LH part
    conv = ComplexConv2D(filters=channel, kernel_size=(3, 3), padding="same", kernel_initializer="complex",
                         init_criterion="he", use_bias=False)(input)
    conv = Activation("sigmoid")(conv)
    out = Multiply()([high_cat, conv])

    conv1 = ComplexConv2D(filters=channel, kernel_size=(3, 3), padding="same", kernel_initializer="complex",
                         init_criterion="he", use_bias=False)(out)

    return conv1

def AFSM(input, input1, channel, ratio):

    input_add = Add()([input, input1])
    input_real = GetReal()(input_add)
    input_imag = GetImag()(input_add)

    # real branch
    squeeze = GlobalAveragePooling2D()(input_real)
    excitation = Convolution2D(filters=channel // ratio, kernel_size=(1, 1), padding="same",
                             kernel_initializer="he_normal", use_bias=False)(squeeze)
    excitation = ReLU()(excitation)
    excitation_1 = Dense(channel, activation="softmax")(excitation)
    excitation_2 = Dense(channel, activation="softmax")(excitation)

    # imag branch
    squeeze1 = GlobalAveragePooling2D()(input_imag)
    excitation1 = Convolution2D(filters=channel // ratio, kernel_size=(1, 1), padding="same",
                             kernel_initializer="he_normal", use_bias=False)(squeeze1)
    excitation1 = ReLU()(excitation1)
    excitation1_1 = Dense(channel, activation="softmax")(excitation1)
    excitation1_2 = Dense(channel, activation="softmax")(excitation1)

    input_att = Concatenate(axis=-1)([excitation_1, excitation1_1])
    input1_att = Concatenate(axis=-1)([excitation_2, excitation1_2])
    scale = Reshape((1, 1, input.shape[-1]))(input_att)
    scale1 = Reshape((1, 1, input.shape[-1]))(input1_att)
    scale_out = Multiply()([input, scale])
    scale_out1 = Multiply()([input1, scale1])

    out = Add()([scale_out, scale_out1])
    out = Lambda((lambda x: K.reshape(x, (-1, input.shape[1], input.shape[2], input.shape[-1]))))(out)

    return out

def dot_product(tensors):

    tensor1, tensor2 = tensors

    return K.batch_dot(tensor1, tensor2, axes=[3, 2])


def Modeling(input, channel, ratio):

    input_real = GetReal()(input)
    input_imag = GetImag()(input)

    # Modeling part
    # real branch
    QK_r = Convolution2D(filters=1, kernel_size=(1, 1), padding="same",
                         kernel_initializer="he_normal", use_bias=False)(input_real)
    QK_r = Lambda((lambda x: K.reshape(x, (-1, 1, input.shape[1] * input.shape[2], 1))))(QK_r)
    QK_r = Permute((1, 3, 2), input_shape=(1, 1, input.shape[1] * input.shape[2]))(QK_r)
    QK_r = Activation("softmax")(QK_r)

    V_r = Convolution2D(filters=channel // ratio, kernel_size=(1, 1), padding="same",
                             kernel_initializer="he_normal", use_bias=False)(input_real)
    V_r = Lambda((lambda x: K.reshape(x, (-1, 1, input.shape[1] * input.shape[2], channel // ratio))))(V_r)

    out_r = Lambda(dot_product)([QK_r, V_r])
    out_r = Convolution2D(filters=channel, kernel_size=(1, 1), padding="same",
                          kernel_initializer="he_normal", use_bias=False)(out_r)

    branch_r = Convolution2D(filters=1, kernel_size=(1, 1), padding="same",
                            kernel_initializer="he_normal", use_bias=False)(input_real)
    branch_r = Activation("sigmoid")(branch_r)

    # imag branch
    QK_i = Convolution2D(filters=1, kernel_size=(1, 1), padding="same",
                         kernel_initializer="he_normal", use_bias=False)(input_imag)
    QK_i = Lambda((lambda x: K.reshape(x, (-1, 1, input.shape[1] * input.shape[2], 1))))(QK_i)
    QK_i = Permute((1, 3, 2), input_shape=(1, 1, input.shape[1] * input.shape[2]))(QK_i)
    QK_i = Activation("softmax")(QK_i)

    V_i = Convolution2D(filters=channel // ratio, kernel_size=(1, 1), padding="same",
                            kernel_initializer="he_normal", use_bias=False)(input_imag)
    V_i = Lambda((lambda x: K.reshape(x, (-1, 1, input.shape[1] * input.shape[2], channel // ratio))))(V_i)

    out_i = Lambda(dot_product)([QK_i, V_i])
    out_i = Convolution2D(filters=channel, kernel_size=(1, 1), padding="same",
                          kernel_initializer="he_normal", use_bias=False)(out_i)

    branch_i = Convolution2D(filters=1, kernel_size=(1, 1), padding="same",
                            kernel_initializer="he_normal", use_bias=False)(input_imag)
    branch_i = Activation("sigmoid")(branch_i)

    hadamard_r = Lambda(lambda x: x * branch_r)(out_r)
    hadamard_i = Lambda(lambda x: x * branch_i)(out_i)

    # Fusion part
    out_real = Add()([input_real, hadamard_r])
    out_imag = Add()([input_imag, hadamard_i])

    trans_out = Concatenate(axis=-1)([out_real, out_imag])

    return trans_out

def scale_Block(input, channel, stride):

    # real part
    input_real = GetReal()(input)
    excitation = Convolution2D(filters=channel, kernel_size=(1, 1), strides=stride, padding='same',
                               kernel_initializer='he_normal', use_bias=False)(input_real)

    # imag part
    input_imag = GetImag()(input)
    excitation1 = Convolution2D(filters=channel, kernel_size=(1, 1), strides=stride, padding='same',
                                kernel_initializer='he_normal', use_bias=False)(input_imag)

    excitation_all = Concatenate(axis=-1)([excitation, excitation1])

    return excitation_all

def CVCA_Block(input, channel, ratio):

    input_real = GetReal()(input)
    if not input_real._keras_shape[-1] == channel:
        raise AssertionError
    else:
        input_imag = GetImag()(input)
        assert input_imag._keras_shape[-1] == channel

    # real branch
    real_pool = GlobalAveragePooling2D()(input_real)
    real_pool = Lambda((lambda x: K.reshape(x, (-1, 1, 1, channel))))(real_pool)
    feat_avg = Convolution2D(filters=channel // ratio, kernel_size=(1, 1), strides=1, padding="same",
                               kernel_initializer="he_normal", use_bias=False)(real_pool)
    feat_avg = LeakyReLU(alpha=0.1)(feat_avg)
    assert feat_avg._keras_shape[1:] == (1, 1, channel // ratio)
    feat_avg = Convolution2D(filters=channel, kernel_size=(1, 1), strides=1, padding="same",
                               kernel_initializer="he_normal", use_bias=False)(feat_avg)
    assert feat_avg._keras_shape[1:] == (1, 1, channel)

    #real_pool1 = GlobalMaxPooling2D()(input_real)
    #real_pool1 = Lambda((lambda x: K.reshape(x, (-1, 1, 1, channel))))(real_pool1)
    #feat_max = Dense(channel // ratio)(real_pool1)
    #feat_max = LeakyReLU(alpha=0.1)(feat_max)
    #assert feat_max._keras_shape[1:] == (1, 1, channel // ratio)
    #feat_max = Dense(channel)(feat_max)
    #assert feat_max._keras_shape[1:] == (1, 1, channel)

    #feat_out = Add()([feat_avg, feat_max])
    #assert feat_out._keras_shape[1:] == (1, 1, channel)
    feat_out = Activation("sigmoid")(feat_avg)

    # imag branch
    imag_pool = GlobalAveragePooling2D()(input_imag)
    imag_pool = Lambda((lambda x: K.reshape(x, (-1, 1, 1, channel))))(imag_pool)
    feat_avg1 = Convolution2D(filters=channel // ratio, kernel_size=(1, 1), strides=1, padding="same",
                               kernel_initializer="he_normal", use_bias=False)(imag_pool)
    feat_avg1 = LeakyReLU(alpha=0.1)(feat_avg1)
    assert feat_avg1._keras_shape[1:] == (1, 1, channel // ratio)
    feat_avg1 = Convolution2D(filters=channel, kernel_size=(1, 1), strides=1, padding="same",
                               kernel_initializer="he_normal", use_bias=False)(feat_avg1)
    assert feat_avg1._keras_shape[1:] == (1, 1, channel)

    #imag_pool1 = GlobalMaxPooling2D()(input_imag)
    #imag_pool1 = Lambda((lambda x: K.reshape(x, (-1, 1, 1, channel))))(imag_pool1)
    #feat_max = Dense(channel // ratio)(imag_pool1)
    #feat_max = LeakyReLU(alpha=0.1)(feat_max)
    #assert feat_max._keras_shape[1:] == (1, 1, channel // ratio)
    #feat_max = Dense(channel)(feat_max)
    #assert feat_max._keras_shape[1:] == (1, 1, channel)

    #feat_out1 = Add()([feat_avg, feat_max])
    #assert feat_out1._keras_shape[1:] == (1, 1, channel)
    feat_out1 = Activation("sigmoid")(feat_avg1)

    real_out = Multiply()([input_real, feat_out])
    imag_out = Multiply()([input_imag, feat_out1])

    feat_all = Concatenate(axis=-1)([real_out, imag_out])
    scale = Lambda((lambda x: K.reshape(x, (-1, input.shape[1], input.shape[2], channel * 2))))(feat_all)

    return scale

def CVPA_Block(input, channel):

    input_real = GetReal()(input)
    input_imag = GetImag()(input)

    # real branch
    excitation = ChannelPooling(axis=-1)(input_real)
    excitation = Lambda((lambda x: K.reshape(x, (-1, input_real.shape[1], input_real.shape[2], 2))))(excitation)
    excitation = Convolution2D(filters=1, kernel_size=(7, 7), padding="same",
                               kernel_initializer="he_normal", use_bias=False)(excitation)
    excitation = Activation("sigmoid")(excitation)

    # imag branch
    excitation1 = ChannelPooling(axis=-1)(input_imag)
    excitation1 = Lambda((lambda x: K.reshape(x, (-1, input_imag.shape[1], input_imag.shape[2], 2))))(excitation1)
    excitation1 = Convolution2D(filters=1, kernel_size=(7, 7), padding="same",
                                kernel_initializer="he_normal", use_bias=False)(excitation1)
    excitation1 = Activation("sigmoid")(excitation1)

    real_out = Multiply()([input_real, excitation])
    imag_out = Multiply()([input_imag, excitation1])

    excitation_all = Concatenate(axis=-1)([real_out, imag_out])
    scale = Lambda((lambda x: K.reshape(x, (-1, input.shape[1], input.shape[2], channel * 2))))(excitation_all)

    return scale

def down_Block(input, channel):

    input_pool = MaxPooling2D(pool_size=(2, 2), strides=(2, 2))(input)

    # real branch
    input_real = GetReal()(input_pool)
    excitation = Convolution2D(filters=channel, kernel_size=(1, 1), strides=1, padding="same",
                               kernel_initializer="he_normal", use_bias=False)(input_real)

    # imag branch
    input_imag = GetImag()(input_pool)
    excitation1 = Convolution2D(filters=channel, kernel_size=(1, 1), strides=1, padding="same",
                                kernel_initializer="he_normal", use_bias=False)(input_imag)

    excitation_all = Concatenate(axis=-1)([excitation, excitation1])

    return excitation_all


def up_Block(input, channel):

    input_real = GetReal()(input)
    excitation = Convolution2D(filters=channel, kernel_size=(1, 1), strides=1, padding="same",
                               kernel_initializer="he_normal", use_bias=False)(input_real)

    input_imag = GetImag()(input)
    excitation1 = Convolution2D(filters=channel, kernel_size=(1, 1), strides=1, padding="same",
                                kernel_initializer="he_normal", use_bias=False)(input_imag)

    excitation_all = Concatenate(axis=-1)([excitation, excitation1])

    return excitation_all


def res_extractor_lum(low, high, high1, high2, gr, gr1):

    high_concat = Concatenate(axis=-1)([GetReal()(high), GetReal()(high1), GetReal()(high2),
                                        GetImag()(high), GetImag()(high1), GetImag()(high2)])

    high_fusion = ComplexConv2D(filters=gr1, kernel_size=(3, 3), padding="same", kernel_initializer="complex",
                                init_criterion="he", use_bias=False)(high_concat)

    # stage 1
    # low-frequency part
    low_feat = res_group(low, gr)
    low_att = Modeling(low_feat, gr, gr)

    # high-frequency part
    high_scale = scale_Block(high, gr1 // 3, 1)
    high1_scale = scale_Block(high1, gr1 // 3, 1)
    high2_scale = scale_Block(high2, gr1 // 3, 1)

    high_feat = rdb_group(high_fusion, high_scale, high1_scale, high2_scale, gr1)

    low_down = down_Block(low_feat, gr * 2)
    high_down = down_Block(high_feat, gr1 * 2)

    # stage 2
    # low-frequency part
    low_feat1 = res_group(low_down, gr * 2)
    low_att1 = Modeling(low_feat1, gr * 2, gr * 2)

    # high-frequency part
    high_scale1 = scale_Block(high_scale, gr1 * 2 // 3, 2)
    high1_scale1 = scale_Block(high1_scale, gr1 * 2 // 3, 2)
    high2_scale1 = scale_Block(high2_scale, gr1 * 2 // 3, 2)

    high_feat1 = rdb_group(high_down, high_scale1, high1_scale1, high2_scale1, gr1 * 2)

    low_down1 = down_Block(low_feat1, gr * 4)
    high_down1 = down_Block(high_feat1, gr1 * 4)

    # stage 3
    # low-frequency part
    low_feat2 = res_group(low_down1, gr * 4)
    low_att2 = Modeling(low_feat2, gr * 4, gr * 4)

    # high-frequency part
    high_scale2 = scale_Block(high_scale1, gr1 * 4 // 3, 2)
    high1_scale2 = scale_Block(high1_scale1, gr1 * 4 // 3, 2)
    high2_scale2 = scale_Block(high2_scale1, gr1 * 4 // 3, 2)

    high_feat2 = rdb_group(high_down1, high_scale2, high1_scale2, high2_scale2, gr1 * 4)

    low_down2 = down_Block(low_feat2, gr * 8)
    high_down2 = down_Block(high_feat2, gr1 * 8)

    # stage 4
    # low-frequency part
    low_feat3 = res_group(low_down2, gr * 8)
    low_att3 = Modeling(low_feat3, gr * 8, gr * 8)

    # high-frequency part
    high_scale3 = scale_Block(high_scale2, gr1 * 8 // 3, 2)
    high1_scale3 = scale_Block(high1_scale2, gr1 * 8 // 3, 2)
    high2_scale3 = scale_Block(high2_scale2, gr1 * 8 // 3, 2)

    high_feat3 = rdb_group(high_down2, high_scale3, high1_scale3, high2_scale3, gr1 * 8)

    HL_fuse = fusion_module(low_att, high_feat, gr)
    HL_fuse1 = fusion_module(low_att1, high_feat1, gr * 2)
    HL_fuse2 = fusion_module(low_att2, high_feat2, gr * 4)
    HL_fuse3 = fusion_module(low_att3, high_feat3, gr * 8)

    HL_cat = Concatenate(axis=-1)([GetReal()(HL_fuse), GetReal()(HL_fuse1), GetReal()(HL_fuse2), GetReal()(HL_fuse3),
                                   GetImag()(HL_fuse), GetImag()(HL_fuse1), GetImag()(HL_fuse2), GetImag()(HL_fuse3)])

    return HL_cat

def res_extractor_color(inputA, inputB, gr):

    # stage 1
    A_feat = res_group(inputA, gr)
    A_pool = down_Block(A_feat, gr * 2)

    B_feat = res_group(inputB, gr)
    B_pool = down_Block(B_feat, gr * 2)

    color_fuse = chroma_map(A_feat, B_feat)

    # stage 2
    A_feat1 = res_group(A_pool, gr * 2)
    A_pool1 = down_Block(A_feat1, gr * 4)

    B_feat1 = res_group(B_pool, gr * 2)
    B_pool1 = down_Block(B_feat1, gr * 4)

    color_fuse1 = chroma_map(A_feat1, B_feat1)

    # stage 3
    A_feat2 = res_group(A_pool1, gr * 4)
    A_pool2 = down_Block(A_feat2, gr * 8)

    B_feat2 = res_group(B_pool1, gr * 4)
    B_pool2 = down_Block(B_feat2, gr * 8)

    color_fuse2 = chroma_map(A_feat2, B_feat2)

    # stage 4
    A_feat3 = res_group(A_pool2, gr * 8)

    B_feat3 = res_group(B_pool2, gr * 8)

    color_fuse3 = chroma_map(A_feat3, B_feat3)

    # Final fuse
    color_up = UpSampling2D(size=(2, 2), data_format=None, interpolation='bilinear')(color_fuse3)
    color_up_1 = UpSampling2D(size=(2, 2), data_format=None, interpolation='bilinear')(color_up)
    color_up_2 = UpSampling2D(size=(2, 2), data_format=None, interpolation='bilinear')(color_up_1)
    color_scale = up_Block(color_up_2, gr)

    color_up1 = UpSampling2D(size=(2, 2), data_format=None, interpolation='bilinear')(color_fuse2)
    color_up1_1 = UpSampling2D(size=(2, 2), data_format=None, interpolation='bilinear')(color_up1)
    color_scale1 = up_Block(color_up1_1, gr)

    color_up2 = UpSampling2D(size=(2, 2), data_format=None, interpolation='bilinear')(color_fuse1)
    color_scale2 = up_Block(color_up2, gr)

    color_cat = Concatenate(axis=-1)([GetReal()(color_fuse), GetReal()(color_scale2), GetReal()(color_scale1), GetReal()(color_scale),
                                      GetImag()(color_fuse), GetImag()(color_scale2), GetImag()(color_scale1), GetImag()(color_scale)])
    #color_fusion = ComplexConv2D(filters=gr * 2, kernel_size=(1, 1), padding="same", kernel_initializer="complex",
                                 #init_criterion="he", use_bias=False)(color_cat)

    color_fusion1 = ComplexConv2D(filters=gr * 4, kernel_size=(3, 3), padding='same', kernel_initializer='complex',
                                  init_criterion='he', use_bias=False)(color_cat)

    feat_gap = GlobalAveragePooling2D()(color_fusion1)

    return feat_gap


def fusion_module(low, high, channel):

    HL_fuse = Concatenate(axis=-1)([GetReal()(low), GetReal()(high),
                                    GetImag()(low), GetImag()(high)])
    #HL_att = CVCA_Block(HL_fuse, channel * 2, channel * 2)
    #HL_att1 = CVPA_Block(HL_att, channel * 2)
    #conv = ComplexConv2D(filters=channel, kernel_size=(3, 3), padding="same", kernel_initializer="complex",
                         #init_criterion='he', use_bias=False)(HL_fuse)
    #feat_sat = Activation("sigmoid")(conv)
    #low_att = Multiply()([feat_sat, low])

    #conv1 = ComplexConv2D(filters=channel, kernel_size=(3, 3), padding="same", kernel_initializer="complex",
                         #init_criterion='he', use_bias=False)(HL_fuse)
    #feat_sat1 = Activation("sigmoid")(conv1)
    #high_att = Multiply()([feat_sat1, high])

    #fuse_cat = Concatenate(axis=-1)([GetReal()(low_att), GetReal()(high_att),
                                     #GetImag()(low_att), GetImag()(high_att)])

    #conv2 = ComplexConv2D(filters=channel, kernel_size=(3, 3), padding="same", kernel_initializer="complex",
                         #init_criterion="he", use_bias=False)(fuse_cat)

    feat_gap = GlobalAveragePooling2D()(HL_fuse)

    return feat_gap

def res_block(x, gr):

    conv = ComplexConv2D(filters=gr, kernel_size=(3, 3), padding="same", kernel_initializer="complex",
                              init_criterion="he", use_bias=False)(x)
    lelu = LeakyReLU(alpha=0.15)(conv)

    conv1 = ComplexConv2D(filters=gr, kernel_size=(3, 3), padding="same", kernel_initializer="complex",
                              init_criterion="he", use_bias=False)(lelu)
    add = Add()([x, conv1])
    lelu1 = LeakyReLU(alpha=0.15)(add)

    return lelu1

def RDBlocks(input_rdb, growth_rate):

    li1 = [Lambda((lambda x: x[:, :, :, :K.int_shape(x)[-1] // 2]), output_shape=(K.int_shape(input_rdb)[1], K.int_shape(input_rdb)[2], K.int_shape(input_rdb)[3] // 2))(input_rdb)]
    li2 = [Lambda((lambda x: x[:, :, :, K.int_shape(x)[-1] // 2:]), output_shape=(K.int_shape(input_rdb)[1], K.int_shape(input_rdb)[2], K.int_shape(input_rdb)[3] // 2))(input_rdb)]
    pas = ComplexConv2D(filters=growth_rate, kernel_size=(3, 3), padding="same", kernel_initializer="complex",
                        init_criterion="he", use_bias=False)(input_rdb)
    pas = LeakyReLU(alpha=0.15)(pas)
    pas1 = Lambda((lambda x: x[:, :, :, :K.int_shape(x)[-1] // 2]), output_shape=(K.int_shape(pas)[1], K.int_shape(pas)[2], K.int_shape(pas)[3] // 2))(pas)
    pas2 = Lambda((lambda x: x[:, :, :, K.int_shape(x)[-1] // 2:]), output_shape=(K.int_shape(pas)[1], K.int_shape(pas)[2], K.int_shape(pas)[3] // 2))(pas)
    for i in range(2, count + 1):
        li1.append(pas1)
        li2.append(pas2)
        out = li1 + li2
        out = Concatenate(axis=-1)(out)
        pas = ComplexConv2D(filters=growth_rate, kernel_size=(3, 3), padding="same", kernel_initializer="complex",
                            init_criterion="he", use_bias=False)(out)
        pas = LeakyReLU(alpha=0.15)(pas)
        pas1 = Lambda((lambda x: x[:, :, :, :K.int_shape(x)[-1] // 2]), output_shape=(K.int_shape(pas)[1], K.int_shape(pas)[2], K.int_shape(pas)[3] // 2))(pas)
        pas2 = Lambda((lambda x: x[:, :, :, K.int_shape(x)[-1] // 2:]), output_shape=(K.int_shape(pas)[1], K.int_shape(pas)[2], K.int_shape(pas)[3] // 2))(pas)

    li1.append(pas1)
    li2.append(pas2)
    out = li1 + li2
    out = Concatenate(axis=-1)(out)
    feat = ComplexConv2D(filters=growth_rate, kernel_size=(1, 1), padding="same", kernel_initializer="complex",
                         init_criterion="he", use_bias=False)(out)
    feat1 = Add()([feat, input_rdb])

    return feat1

def ms_block(input, channel):

    # scale 1
    conv_33 = ComplexConv2D(filters=channel, kernel_size=(3, 3), strides=2, padding="same", kernel_initializer="complex",
                         init_criterion="he", use_bias=False)(input)

    # scale 2
    conv_55 = ComplexConv2D(filters=channel, kernel_size=(5, 5), strides=2, padding="same", kernel_initializer="complex",
                           init_criterion="he", use_bias=False)(input)

    # scale 3
    conv_77 = ComplexConv2D(filters=channel, kernel_size=(7, 7), strides=2, padding="same", kernel_initializer="complex",
                         init_criterion="he", use_bias=False)(input)

    feat_concat = Concatenate(axis=-1)([GetReal()(conv_33), GetReal()(conv_55), GetReal()(conv_77),
                                        GetImag()(conv_33), GetImag()(conv_55), GetImag()(conv_77)])

    return feat_concat

class dtcwtLayer_RGB(Layer):

    def __init__(self, **kwargs):
        (super(dtcwtLayer_RGB, self).__init__)(**kwargs)
        self.__name__ = "dtcwtLayer"

    def call(self, input):
        xfm = Transform2d(biort="near_sym_b", qshift="qshift_b")
        x = xfm.forward_channels(input, data_format="nhwc", nlevels=1)
        output_low = x.lowpass_op
        high_0_list = []
        for is_imag in range(2):
            for j in range(6):
                for i in range(1):
                    if is_imag == 0:
                        high_0_list.append(K.expand_dims(tf.math.real(x.highpasses_ops[0][:, :, :, i, j]), 3))
                    elif is_imag == 1:
                        high_0_list.append(K.expand_dims(tf.math.imag(x.highpasses_ops[0][:, :, :, i, j]), 3))
                    else:
                        raise ValueError

        output_high_0 = K.concatenate(high_0_list, axis=3)
        output_LH = K.concatenate([K.expand_dims(output_high_0[:, :, :, 0], 3), K.expand_dims(output_high_0[:, :, :, 5], 3),
         K.expand_dims(output_high_0[:, :, :, 6], 3), K.expand_dims(output_high_0[:, :, :, 11], 3)], axis=3)
        output_HL = K.concatenate([
         K.expand_dims(output_high_0[:, :, :, 2], 3), K.expand_dims(output_high_0[:, :, :, 3], 3),
         K.expand_dims(output_high_0[:, :, :, 8], 3), K.expand_dims(output_high_0[:, :, :, 9], 3)], axis=3)
        output_HH = K.concatenate([
         K.expand_dims(output_high_0[:, :, :, 1], 3), K.expand_dims(output_high_0[:, :, :, 4], 3),
         K.expand_dims(output_high_0[:, :, :, 7], 3), K.expand_dims(output_high_0[:, :, :, 10], 3)], axis=3)
        return [output_low, output_LH, output_HL, output_HH]

    def get_config(self):
        base_config = super(dtcwtLayer_RGB, self).get_config()
        return dict(list(base_config.items()))

    def compute_output_shape(self, input_shape):
        out_shape = (input_shape[0], input_shape[1], input_shape[2], input_shape[3])
        out_shape_h0 = (input_shape[0], input_shape[1] // 2, input_shape[2] // 2, input_shape[3] * 4)
        out_shape_h1 = (input_shape[0], input_shape[1] // 2, input_shape[2] // 2, input_shape[3] * 4)
        out_shape_h2 = (input_shape[0], input_shape[1] // 2, input_shape[2] // 2, input_shape[3] * 4)

        return [out_shape, out_shape_h0, out_shape_h1, out_shape_h2]


def dual_complex_model():

    channelAxis = 1 if K.image_data_format() == "channels_first" else -1
    bnArgs = {'axis': channelAxis,
              'momentum': 0.9,
              'epsilon': 0.0001}

    RGB_image = Input(shape=(224, 224, 3))
    L, A, B = Lambda(channel_split)(RGB_image)

    # L channel
    L_low, L_LH, L_HL, L_HH = dtcwtLayer_RGB()(L)
    O = Imag_get_rgb(L_low, (1, 1), (1, 1), 0, "0", bnArgs)
    L_cpx = Concatenate(channelAxis)([L_low, O])

    L_conv = ms_block(L_cpx, 3)
    L_conv1 = ComplexConv2D(filters=9, kernel_size=(3, 3), padding="same", kernel_initializer="complex",
                           init_criterion="he", use_bias=False)(L_conv)

    L_concat = res_extractor_lum(L_conv1, L_LH, L_HL, L_HH, 9, 9)

    # A channel
    O = Imag_get_rgb(A, (1, 1), (1, 1), 0, "0", bnArgs)
    A_cpx = Concatenate(channelAxis)([A, O])
    A_conv = ComplexConv2D(filters=8, kernel_size=(3, 3), strides=2, padding="same", kernel_initializer="complex",
                           init_criterion="he", use_bias=False)(A_cpx)

    # B channel
    O = Imag_get_rgb(B, (1, 1), (1, 1), 0, "0", bnArgs)
    B_cpx = Concatenate(channelAxis)([B, O])
    B_conv = ComplexConv2D(filters=8, kernel_size=(3, 3), strides=2, padding="same", kernel_initializer="complex",
                           init_criterion="he", use_bias=False)(B_cpx)

    color_feat = res_extractor_color(A_conv, B_conv, 8)

    feat_concat = Concatenate(axis=-1)([GetReal()(L_concat), GetReal()(color_feat),
                                        GetImag()(L_concat), GetImag()(color_feat)])

    # score regression
    fusion_fc = ComplexDense(302)(feat_concat)
    fusion_fc = LeakyReLU(alpha=0.15)(fusion_fc)
    fusion_drop = Dropout(0.35)(fusion_fc)

    fusion_fc1 = ComplexDense(256)(fusion_drop)
    fusion_fc1 = LeakyReLU(alpha=0.15)(fusion_fc1)
    fusion_drop1 = Dropout(0.35)(fusion_fc1)

    fusion_fc2 = ComplexDense(256)(fusion_drop1)
    #fusion_fc2 = LeakyReLU(alpha=0.1)(fusion_fc2)
    #fusion_drop2 = Dropout(0.3)(fusion_fc2)

    predictions = ComplexDense(1)(fusion_fc2)
    predictions_abs = GetAbs()(predictions)

    model_all = Model(input=RGB_image, output=predictions_abs, name="LQA_model")

    return model_all

