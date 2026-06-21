import tensorflow as tf
import keras
from keras import layers, models, ops
import numpy as np

print("TensorFlow version:", tf.__version__)
print("Keras version:", keras.__version__)

@keras.saving.register_keras_serializable()
class SoftDiceLoss(keras.losses.Loss):
    def __init__(self, name="soft_dice_loss", **kwargs):
        super().__init__(name=name, **kwargs)

    def call(self, y_true, y_pred):
        probs = ops.sigmoid(y_pred)
        num = ops.shape(y_true)[0]
        m1 = ops.reshape(probs, (num, -1))
        m2 = ops.reshape(y_true, (num, -1))
        intersection = m1 * m2
        score = 2.0 * (ops.sum(intersection, axis=1) + 1.0) / (ops.sum(m1, axis=1) + ops.sum(m2, axis=1) + 1.0)
        return 1.0 - ops.mean(score)

@keras.saving.register_keras_serializable()
class LogCoshLoss(keras.losses.Loss):
    def __init__(self, name="log_cosh_loss", **kwargs):
        super().__init__(name=name, **kwargs)

    def call(self, y_true, y_pred):
        ey_t = y_true - y_pred
        return ops.mean(ops.log(ops.cosh(ey_t + 1e-12)))

@keras.saving.register_keras_serializable()
class BoundaryLoss(keras.losses.Loss):
    def __init__(self, idc=None, name="boundary_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.idc = idc if idc is not None else [1]

    def call(self, probs, dist_maps):
        # probs and dist_maps are expected to be (B, H, W, C)
        pc = ops.take(probs, self.idc, axis=-1)
        dc = ops.take(dist_maps, self.idc, axis=-1)
        multipled = pc * dc
        return ops.mean(multipled)

def structure_loss(y_true, y_pred):
    # Weighted BCE + Weighted IoU (from PraNet)
    mask = y_true
    # Compute weighted mask density using 31x31 average pooling
    padded_mask = ops.pad(mask, [[0, 0], [15, 15], [15, 15], [0, 0]], mode="constant")
    avg_pool_mask = layers.AveragePooling2D(pool_size=31, strides=1, padding="valid")(padded_mask)
    
    weit = 1.0 + 5.0 * ops.absolute(avg_pool_mask - mask)
    
    # Weighted BCE
    wbce = keras.losses.binary_crossentropy(y_true, y_pred, from_logits=True)
    if len(ops.shape(wbce)) < 4:
        wbce = ops.expand_dims(wbce, axis=-1)
    wbce = ops.sum(weit * wbce, axis=(1, 2)) / (ops.sum(weit, axis=(1, 2)) + 1e-8)
    
    # Weighted IoU
    pred = ops.sigmoid(y_pred)
    inter = ops.sum((pred * mask) * weit, axis=(1, 2))
    union = ops.sum((pred + mask) * weit, axis=(1, 2))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
    
    return ops.mean(wbce + wiou)

class IBN(layers.Layer):
    def __init__(self, planes, ratio=0.5, **kwargs):
        super().__init__(**kwargs)
        self.planes = planes
        self.ratio = ratio
        self.half = int(planes * ratio)
        self.in_norm = layers.InstanceNormalization(axis=-1)
        self.bn_norm = layers.BatchNormalization(axis=-1)

    def call(self, x):
        split1 = x[..., :self.half]
        split2 = x[..., self.half:]
        out1 = self.in_norm(split1)
        out2 = self.bn_norm(split2)
        return ops.concatenate([out1, out2], axis=-1)

class SELayer(layers.Layer):
    def __init__(self, channel, reduction=16, **kwargs):
        super().__init__(**kwargs)
        self.channel = channel
        self.reduction = reduction
        self.pool = layers.GlobalAveragePooling2D(keepdims=True)
        self.fc = models.Sequential([
            layers.Dense(int(channel / reduction), use_bias=False, activation="relu"),
            layers.Dense(channel, use_bias=False, activation="sigmoid")
        ])

    def call(self, x):
        y = self.pool(x)
        y = self.fc(y)
        return x * y

class ASPP_module(layers.Layer):
    def __init__(self, planes, rate, **kwargs):
        super().__init__(**kwargs)
        padding = "valid" if rate == 1 else "same"
        self.conv = layers.Conv2D(planes, kernel_size=1 if rate == 1 else 3, padding=padding, dilation_rate=rate, use_bias=False)
        self.bn = layers.BatchNormalization()
        self.relu = layers.ReLU()

    def call(self, x):
        return self.relu(self.bn(self.conv(x)))

class ASPP(layers.Layer):
    def __init__(self, planes, rates, **kwargs):
        super().__init__(**kwargs)
        self.aspp1 = ASPP_module(planes, rate=rates[0])
        self.aspp2 = ASPP_module(planes, rate=rates[1])
        self.aspp3 = ASPP_module(planes, rate=rates[2])
        self.aspp4 = ASPP_module(planes, rate=rates[3])
        self.relu = layers.ReLU()
        self.global_avg_pool = models.Sequential([
            layers.GlobalAveragePooling2D(keepdims=True),
            layers.Conv2D(planes, kernel_size=1, use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU()
        ])
        self.conv1 = layers.Conv2D(planes, kernel_size=1, use_bias=False)
        self.bn1 = layers.BatchNormalization()

    def call(self, x):
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        x5 = self.global_avg_pool(x)
        
        target_shape = ops.shape(x4)[1:3]
        x5 = ops.image.resize(x5, target_shape, interpolation="bilinear")
        
        feat = ops.concatenate([x1, x2, x3, x4, x5], axis=-1)
        return self.relu(self.bn1(self.conv1(feat)))

class ASPP_simple(layers.Layer):
    def __init__(self, planes, rates=[1, 6, 12, 18], **kwargs):
        super().__init__(**kwargs)
        self.aspp0 = models.Sequential([
            layers.Conv2D(planes, kernel_size=1, use_bias=False),
            layers.BatchNormalization()
        ])
        self.aspp1 = models.Sequential([
            layers.Conv2D(planes, kernel_size=3, padding="same", dilation_rate=rates[1], use_bias=False),
            layers.BatchNormalization()
        ])
        self.aspp2 = models.Sequential([
            layers.Conv2D(planes, kernel_size=3, padding="same", dilation_rate=rates[2], use_bias=False),
            layers.BatchNormalization()
        ])
        self.aspp3 = models.Sequential([
            layers.Conv2D(planes, kernel_size=3, padding="same", dilation_rate=rates[3], use_bias=False),
            layers.BatchNormalization()
        ])
        self.global_avg_pool = models.Sequential([
            layers.GlobalAveragePooling2D(keepdims=True),
            layers.Conv2D(planes, kernel_size=1, use_bias=False)
        ])
        self.reduce = models.Sequential([
            layers.Conv2D(planes * 5, planes, kernel_size=1, use_bias=False),
            layers.BatchNormalization()
        ])

    def call(self, x):
        x0 = self.aspp0(x)
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.global_avg_pool(x)
        
        target_shape = ops.shape(x3)[1:3]
        x4 = ops.image.resize(x4, target_shape, interpolation="bilinear")
        
        feat = ops.concatenate([x0, x1, x2, x3, x4], axis=-1)
        return self.reduce(feat)

# Exact Max Pooling and Max Unpooling using TensorFlow backend operations for SegNet
class MaxPoolingWithArgmax2D(layers.Layer):
    def __init__(self, pool_size=(2, 2), strides=(2, 2), padding="same", **kwargs):
        super().__init__(**kwargs)
        self.pool_size = pool_size
        self.strides = strides
        self.padding = padding.upper()

    def call(self, inputs):
        output, argmax = tf.nn.max_pool_with_argmax(
            inputs,
            ksize=self.pool_size,
            strides=self.strides,
            padding=self.padding,
            include_batch_in_index=True
        )
        return output, argmax

class MaxUnpooling2D(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        pooled, argmax, original_tensor = inputs
        pooled_flat = tf.reshape(pooled, [-1])
        argmax_flat = tf.reshape(argmax, [-1])
        
        target_shape = tf.shape(original_tensor)
        size = tf.reduce_prod(target_shape)
        
        indices = tf.expand_dims(argmax_flat, axis=-1)
        delta = tf.scatter_nd(indices, pooled_flat, shape=[size])
        return tf.reshape(delta, target_shape)

def conv3x3_keras(filters, strides=1, dilation=1):
    return layers.Conv2D(filters, kernel_size=3, strides=strides, padding="same", dilation_rate=dilation, use_bias=False)

def conv1x1_keras(filters, strides=1):
    return layers.Conv2D(filters, kernel_size=1, strides=strides, padding="same", use_bias=False)

class BasicBlockKeras(layers.Layer):
    expansion = 1
    def __init__(self, filters, strides=1, downsample=None, dilation=1, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = conv3x3_keras(filters, strides, dilation)
        self.bn1 = layers.BatchNormalization()
        self.relu = layers.ReLU()
        self.conv2 = conv3x3_keras(filters, 1, 1)
        self.bn2 = layers.BatchNormalization()
        self.downsample = downsample

    def call(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out = out + residual
        return self.relu(out)

class BottleneckKeras(layers.Layer):
    expansion = 4
    def __init__(self, planes, stride=1, rate=1, downsample=None, gn=False, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = layers.Conv2D(planes, kernel_size=1, use_bias=False)
        self.bn1 = layers.GroupNormalization(groups=32) if gn else layers.BatchNormalization()
        
        self.conv2 = layers.Conv2D(planes, kernel_size=3, strides=stride, dilation_rate=rate, padding="same", use_bias=False)
        self.bn2 = layers.GroupNormalization(groups=32) if gn else layers.BatchNormalization()
        
        self.conv3 = layers.Conv2D(planes * 4, kernel_size=1, use_bias=False)
        self.bn3 = layers.GroupNormalization(groups=32) if gn else layers.BatchNormalization()
        
        self.relu = layers.ReLU()
        self.downsample = downsample

    def call(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.downsample is not None:
            residual = self.downsample(x)
        
        out = out + residual
        return self.relu(out)

class ResNetCustomKeras(layers.Layer):
    def __init__(self, block, layers_list, os=32, gn=False, **kwargs):
        super().__init__(**kwargs)
        self.inplanes = 64
        if os == 16:
            strides = [1, 2, 2, 1]
            rates = [1, 1, 1, 2]
        elif os == 8:
            strides = [1, 2, 1, 1]
            rates = [1, 1, 2, 2]
        elif os == 32:
            strides = [1, 2, 2, 2]
            rates = [1, 1, 1, 1]
        else:
            raise NotImplementedError
            
        self.conv1 = layers.Conv2D(64, kernel_size=7, strides=2, padding="same", use_bias=False)
        self.bn1 = layers.GroupNormalization(groups=32) if gn else layers.BatchNormalization()
        self.relu = layers.ReLU()
        self.maxpool = layers.MaxPooling2D(pool_size=3, strides=2, padding="same")
        
        self.layer1 = self._make_layer(block, 64, layers_list[0], stride=strides[0], rate=rates[0], gn=gn)
        self.layer2 = self._make_layer(block, 128, layers_list[1], stride=strides[1], rate=rates[1], gn=gn)
        self.layer3 = self._make_layer(block, 256, layers_list[2], stride=strides[2], rate=rates[2], gn=gn)
        self.layer4 = self._make_layer(block, 512, layers_list[3], stride=strides[3], rate=rates[3], gn=gn)

    def _make_layer(self, block, planes, blocks, stride=1, rate=1, gn=False):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = models.Sequential([
                layers.Conv2D(planes * block.expansion, kernel_size=1, strides=stride, use_bias=False),
                layers.GroupNormalization(groups=32) if gn else layers.BatchNormalization()
            ])
        
        layer_list = []
        layer_list.append(block(planes, stride=stride, rate=rate, downsample=downsample, gn=gn))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layer_list.append(block(planes, gn=gn))
        return models.Sequential(layer_list)

    def call(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        c1 = self.relu(x)
        x = self.maxpool(c1)
        
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c5, c2

class ResNet34Keras(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.inplanes = 64
        self.conv1 = layers.Conv2D(64, kernel_size=7, strides=2, padding="same", use_bias=False)
        self.bn1 = layers.BatchNormalization()
        self.relu = layers.ReLU()
        self.maxpool = layers.MaxPooling2D(pool_size=3, strides=2, padding="same")
        self.layer1 = self._make_layer(BasicBlockKeras, 64, 3)
        self.layer2 = self._make_layer(BasicBlockKeras, 128, 4, stride=2)
        self.layer3 = self._make_layer(BasicBlockKeras, 256, 6, stride=2)
        self.layer4 = self._make_layer(BasicBlockKeras, 512, 3, stride=2)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = models.Sequential([
                conv1x1_keras(planes * block.expansion, strides=stride),
                layers.BatchNormalization()
            ])
        layer_list = []
        layer_list.append(block(planes, strides=stride, downsample=downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layer_list.append(block(planes))
        return models.Sequential(layer_list)

    def call(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        c1 = self.relu(x)
        x = self.maxpool(c1)
        
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c5, c2

def ResNet50Keras(os=32, gn=False):
    return ResNetCustomKeras(BottleneckKeras, [3, 4, 6, 3], os=os, gn=gn)

def ResNet101Keras(os=32, gn=False):
    return ResNetCustomKeras(BottleneckKeras, [3, 4, 23, 3], os=os, gn=gn)

# --- U-Net ---
def double_conv_block(x, out_ch):
    x = layers.Conv2D(out_ch, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(out_ch, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x

def Unet(input_shape=(224, 224, 3), out_ch=1):
    inputs = layers.Input(shape=input_shape)
    c1 = double_conv_block(inputs, 64)
    p1 = layers.MaxPooling2D(2)(c1)
    c2 = double_conv_block(p1, 128)
    p2 = layers.MaxPooling2D(2)(c2)
    c3 = double_conv_block(p2, 256)
    p3 = layers.MaxPooling2D(2)(c3)
    c4 = double_conv_block(p3, 512)
    p4 = layers.MaxPooling2D(2)(c4)
    c5 = double_conv_block(p4, 1024)
    
    up6 = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    merge6 = layers.Concatenate(axis=-1)([up6, c4])
    c6 = double_conv_block(merge6, 512)
    
    up7 = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6)
    merge7 = layers.Concatenate(axis=-1)([up7, c3])
    c7 = double_conv_block(merge7, 256)
    
    up8 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7)
    merge8 = layers.Concatenate(axis=-1)([up8, c2])
    c8 = double_conv_block(merge8, 128)
    
    up9 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8)
    merge9 = layers.Concatenate(axis=-1)([up9, c1])
    c9 = double_conv_block(merge9, 64)
    
    outputs = layers.Conv2D(out_ch, 1)(c9)
    return models.Model(inputs=inputs, outputs=outputs, name="Unet")

# --- SegNet ---
def SegNet(input_shape=(224, 224, 3), output_channels=1):
    inputs = layers.Input(shape=input_shape)
    
    # Encoder Stage 1
    x = layers.Conv2D(64, 3, padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x_01 = layers.ReLU()(x)
    x, idx_0 = MaxPoolingWithArgmax2D()(x_01)
    
    # Encoder Stage 2
    x = layers.Conv2D(128, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x_11 = layers.ReLU()(x)
    x, idx_1 = MaxPoolingWithArgmax2D()(x_11)
    
    # Encoder Stage 3
    x = layers.Conv2D(256, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x_22 = layers.ReLU()(x)
    x, idx_2 = MaxPoolingWithArgmax2D()(x_22)
    
    # Encoder Stage 4
    x = layers.Conv2D(512, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x_32 = layers.ReLU()(x)
    x, idx_3 = MaxPoolingWithArgmax2D()(x_32)
    
    # Encoder Stage 5
    x = layers.Conv2D(512, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x_42 = layers.ReLU()(x)
    x, idx_4 = MaxPoolingWithArgmax2D()(x_42)
    
    # Decoder Stage 5
    x = layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(x)
    x = layers.Conv2D(512, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)    
    # Decoder Stage 4
    x = layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(x)
    x = layers.Conv2D(512, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # Decoder Stage 3
    x = layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(x)
    x = layers.Conv2D(128, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # Decoder Stage 2
    x = layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(x)
    x = layers.Conv2D(128, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # Decoder Stage 1
    x = layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(x)
    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    out = layers.Conv2D(output_channels, 3, padding="same")(x)
    return models.Model(inputs=inputs, outputs=out, name="SegNet")

# --- FCN family ---
def get_vgg_features(input_tensor):
    vgg = keras.applications.VGG16(include_top=False, weights=None, input_tensor=input_tensor)
    outputs = {
        'x1': vgg.get_layer('block1_pool').output,  # /2
        'x2': vgg.get_layer('block2_pool').output,  # /4
        'x3': vgg.get_layer('block3_pool').output,  # /8
        'x4': vgg.get_layer('block4_pool').output,  # /16
        'x5': vgg.get_layer('block5_pool').output   # /32
    }
    return outputs

def FCN32s(input_shape=(224, 224, 3), n_class=1):
    inputs = layers.Input(shape=input_shape)
    vgg = get_vgg_features(inputs)
    x5 = vgg['x5']
    
    score = layers.Conv2DTranspose(512, 3, strides=2, padding="same")(x5)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2DTranspose(256, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2DTranspose(128, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2DTranspose(64, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2DTranspose(32, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2D(n_class, 1)(score)
    return models.Model(inputs=inputs, outputs=score, name="FCN32s")

def FCN16s(input_shape=(224, 224, 3), n_class=1):
    inputs = layers.Input(shape=input_shape)
    vgg = get_vgg_features(inputs)
    x5 = vgg['x5']
    x4 = vgg['x4']
    
    score = layers.Conv2DTranspose(512, 3, strides=2, padding="same")(x5)
    score = layers.ReLU()(score)
    score = layers.Add()([score, x4])
    score = layers.BatchNormalization()(score)
    
    score = layers.Conv2DTranspose(256, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2DTranspose(128, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2DTranspose(64, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2DTranspose(32, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2D(n_class, 1)(score)
    return models.Model(inputs=inputs, outputs=score, name="FCN16s")

def FCN8s(input_shape=(224, 224, 3), n_class=1):
    inputs = layers.Input(shape=input_shape)
    vgg = get_vgg_features(inputs)
    x5 = vgg['x5']
    x4 = vgg['x4']
    x3 = vgg['x3']
    
    score = layers.Conv2DTranspose(512, 3, strides=2, padding="same")(x5)
    score = layers.ReLU()(score)
    score = layers.Add()([score, x4])
    score = layers.BatchNormalization()(score)
    
    score = layers.Conv2DTranspose(256, 3, strides=2, padding="same")(score)
    score = layers.ReLU()(score)
    score = layers.Add()([score, x3])
    score = layers.BatchNormalization()(score)
    
    score = layers.Conv2DTranspose(128, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2DTranspose(64, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2DTranspose(32, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2D(n_class, 1)(score)
    return models.Model(inputs=inputs, outputs=score, name="FCN8s")

def FCNs(input_shape=(224, 224, 3), n_class=1):
    inputs = layers.Input(shape=input_shape)
    vgg = get_vgg_features(inputs)
    x5 = vgg['x5']
    x4 = vgg['x4']
    x3 = vgg['x3']
    x2 = vgg['x2']
    x1 = vgg['x1']
    
    score = layers.Conv2DTranspose(512, 3, strides=2, padding="same")(x5)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    score = layers.Add()([score, x4])
    
    score = layers.Conv2DTranspose(256, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    score = layers.Add()([score, x3])
    
    score = layers.Conv2DTranspose(128, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    score = layers.Add()([score, x2])
    
    score = layers.Conv2DTranspose(64, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    score = layers.Add()([score, x1])
    
    score = layers.Conv2DTranspose(32, 3, strides=2, padding="same")(score)
    score = layers.BatchNormalization()(score)
    score = layers.ReLU()(score)
    
    score = layers.Conv2D(n_class, 1)(score)
    return models.Model(inputs=inputs, outputs=score, name="FCNs")

# --- Deeplabv3plus ---
def Deeplabv3plus(input_shape=(224, 224, 3), n_classes=1, os=16, backbone_type='resnet101'):
    inputs = layers.Input(shape=input_shape)
    
    if os == 16:
        rates = [1, 6, 12, 18]
    elif os == 8 or os == 32:
        rates = [1, 12, 24, 36]
    else:
        raise NotImplementedError
        
    if backbone_type == 'resnet101':
        backbone = ResNet101Keras(os=os)
        low_ch = 256
    elif backbone_type == 'resnet50':
        backbone = ResNet50Keras(os=os)
        low_ch = 256
    elif backbone_type == 'resnet34':
        backbone = ResNet34Keras()
        low_ch = 64
    else:
        raise NotImplementedError
        
    c5, c2 = backbone(inputs)
    
    if os == 32:
        c5 = layers.UpSampling2D(size=(4, 4), interpolation="bilinear")(c5)
        
    aspp_out = ASPP(256, rates)(c5)
    
    low_feat = layers.Conv2D(48, kernel_size=1, use_bias=False)(c2)
    low_feat = layers.BatchNormalization()(low_feat)
    
    target_shape = ops.shape(low_feat)[1:3]
    aspp_out_up = ops.image.resize(aspp_out, target_shape, interpolation="bilinear")
    
    x = layers.Concatenate(axis=-1)([aspp_out_up, low_feat])
    
    last_conv = models.Sequential([
        layers.Conv2D(256, kernel_size=3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Conv2D(256, kernel_size=3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Conv2D(n_classes, kernel_size=1)
    ])
    out = last_conv(x)
    
    # Final upsample
    out = ops.image.resize(out, ops.shape(inputs)[1:3], interpolation="bilinear")
    return models.Model(inputs=inputs, outputs=out, name="Deeplabv3plus")

# --- CPFNet ---
class SeparableConv2dKeras(layers.Layer):
    def __init__(self, planes, kernel_size=3, strides=1, padding="same", dilation=1, **kwargs):
        super().__init__(**kwargs)
        self.depthwise = layers.DepthwiseConv2D(kernel_size=kernel_size, strides=strides, padding=padding, dilation_rate=dilation, use_bias=False)
        self.bn = layers.BatchNormalization()
        self.pointwise = layers.Conv2D(planes, kernel_size=1, use_bias=False)

    def call(self, x):
        return self.pointwise(self.bn(self.depthwise(x)))

class ConvBnReluKeras(layers.Layer):
    def __init__(self, out_planes, ksize, stride=1, pad="same", dilation=1, has_bn=True, has_relu=True, **kwargs):
        super().__init__(**kwargs)
        self.conv = layers.Conv2D(out_planes, kernel_size=ksize, strides=stride, padding=pad, dilation_rate=dilation, use_bias=False)
        self.bn = layers.BatchNormalization() if has_bn else None
        self.relu = layers.ReLU() if has_relu else None

    def call(self, x):
        x = self.conv(x)
        if self.bn:
            x = self.bn(x)
        if self.relu:
            x = self.relu(x)
        return x

class SAPblockKeras(layers.Layer):
    def __init__(self, in_channels, **kwargs):
        super().__init__(**kwargs)
        self.in_channels = in_channels
        self.bn0 = layers.BatchNormalization()
        self.bn1 = layers.BatchNormalization()
        self.bn2 = layers.BatchNormalization()
        self.conv1x1_1 = layers.Conv2D(in_channels, kernel_size=1, use_bias=False)
        self.conv1x1_2 = layers.Conv2D(in_channels, kernel_size=1, use_bias=False)
        self.conv3x3_1 = layers.Conv2D(in_channels // 2, kernel_size=3, padding="same", use_bias=False)
        self.conv3x3_2 = layers.Conv2D(2, kernel_size=3, padding="same", use_bias=False)
        self.conv_last = ConvBnReluKeras(in_channels, ksize=1)
        self.relu = layers.ReLU()

    def build(self, input_shape):
        self.conv3x3_kernel = self.add_weight(
            shape=(3, 3, self.in_channels, self.in_channels),
            initializer="glorot_uniform",
            trainable=True,
            name="shared_conv3x3_kernel"
        )
        self.gamma = self.add_weight(
            shape=(1,),
            initializer="zeros",
            trainable=True,
            name="gamma"
        )

    def call(self, x):
        # Dilation 1
        branches_1 = tf.nn.convolution(x, self.conv3x3_kernel, padding="SAME", dilations=[1, 1, 1, 1])
        branches_1 = self.bn0(branches_1)
        
        # Dilation 2
        branches_2 = tf.nn.convolution(x, self.conv3x3_kernel, padding="SAME", dilations=[1, 2, 2, 1])
        branches_2 = self.bn1(branches_2)
        
        # Dilation 4
        branches_3 = tf.nn.convolution(x, self.conv3x3_kernel, padding="SAME", dilations=[1, 4, 4, 1])
        branches_3 = self.bn2(branches_3)
        
        feat = ops.concatenate([branches_1, branches_2], axis=-1)
        feat = self.relu(self.conv1x1_1(feat))
        feat = self.relu(self.conv3x3_1(feat))
        att = self.conv3x3_2(feat)
        att = ops.softmax(att, axis=-1)
        
        att_1 = ops.expand_dims(att[..., 0], axis=-1)
        att_2 = ops.expand_dims(att[..., 1], axis=-1)
        
        fusion_1_2 = att_1 * branches_1 + att_2 * branches_2
        
        feat1 = ops.concatenate([fusion_1_2, branches_3], axis=-1)
        feat1 = self.relu(self.conv1x1_2(feat1))
        feat1 = self.relu(self.conv3x3_1(feat1))
        att1 = self.conv3x3_2(feat1)
        att1 = ops.softmax(att1, axis=-1)
        
        att_1_2 = ops.expand_dims(att1[..., 0], axis=-1)
        att_3 = ops.expand_dims(att1[..., 1], axis=-1)
        
        ax = self.relu(self.gamma * (att_1_2 * fusion_1_2 + att_3 * branches_3) + (1.0 - self.gamma) * x)
        ax = self.conv_last(ax)
        return ax

class GPG_Keras(layers.Layer):
    def __init__(self, num_inputs, width=512, **kwargs):
        super().__init__(**kwargs)
        self.num_inputs = num_inputs
        self.convs = [
            models.Sequential([
                layers.Conv2D(width, kernel_size=3, padding="same", use_bias=False),
                layers.BatchNormalization(),
                layers.ReLU()
            ]) for _ in range(num_inputs)
        ]
        self.conv_out = models.Sequential([
            layers.Conv2D(width, kernel_size=1, use_bias=False),
            layers.BatchNormalization()
        ])
        self.dilations = [
            models.Sequential([
                SeparableConv2dKeras(width, kernel_size=3, padding="same", dilation=(2**i)),
                layers.BatchNormalization(),
                layers.ReLU()
            ]) for i in range(num_inputs)
        ]

    def call(self, inputs):
        feats = [self.convs[i](inputs[i]) for i in range(self.num_inputs)]
        target_shape = ops.shape(feats[-1])[1:3]
        
        upsampled_feats = []
        for i in range(self.num_inputs - 1):
            upsampled_feats.append(ops.image.resize(feats[i], target_shape, interpolation="bilinear"))
        upsampled_feats.append(feats[-1])
        
        feat = ops.concatenate(upsampled_feats, axis=-1)
        dilated_feats = [self.dilations[i](feat) for i in range(self.num_inputs)]
        feat_out = ops.concatenate(dilated_feats, axis=-1)
        return self.conv_out(feat_out)

class DecoderBlockCPFNet(layers.Layer):
    def __init__(self, in_planes, out_planes, last=False, **kwargs):
        super().__init__(**kwargs)
        self.conv_3x3 = ConvBnReluKeras(in_planes, ksize=3)
        self.conv_1x1 = ConvBnReluKeras(out_planes, ksize=1)
        self.last = last

    def call(self, x):
        if not self.last:
            x = self.conv_3x3(x)
        x = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x)
        x = self.conv_1x1(x)
        return x

def CPFNet(input_shape=(224, 224, 3), out_planes=1):
    inputs = layers.Input(shape=input_shape)
    backbone = ResNet34Keras()
    c5, c2 = backbone(inputs) # wait, ResNet34Keras returns c5, c2. Let's make a version that extracts intermediates c1, c2, c3, c4, c5
    # Since ResNet34Keras returns c5 (layer 4) and c2 (layer 1), let's implement standard resnet intermediates explicitly
    # Let's rebuild the ResNet backbone functionally inside CPFNet for exact layer mapping:
    resnet = ResNet34Keras()
    x = resnet.conv1(inputs)
    x = resnet.bn1(x)
    c1 = resnet.relu(x) # 1/2
    x = resnet.maxpool(c1)
    c2 = resnet.layer1(x) # 1/4
    c3 = resnet.layer2(c2) # 1/8
    c4 = resnet.layer3(c3) # 1/16
    c5 = resnet.layer4(c4) # 1/32
    
    m2 = GPG_Keras(num_inputs=4, width=64)([c5, c4, c3, c2])
    m3 = GPG_Keras(num_inputs=3, width=128)([c5, c4, c3])
    m4 = GPG_Keras(num_inputs=2, width=256)([c5, c4])
    
    c5 = SAPblockKeras(512)(c5)
    
    d4 = DecoderBlockCPFNet(512, 256, last=True)(c5)
    d4 = layers.ReLU()(d4 + m4)
    
    d3 = DecoderBlockCPFNet(256, 128)(d4)
    d3 = layers.ReLU()(d3 + m3)
    
    d2 = DecoderBlockCPFNet(128, 64)(d3)
    d2 = layers.ReLU()(d2 + m2)
    
    d1 = DecoderBlockCPFNet(64, 32)(d2) + c1
    
    # Main head
    d1_up = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(d1)
    fm = ConvBnReluKeras(32, ksize=1)(d1_up)
    fm = ConvBnReluKeras(32, ksize=3)(fm)
    out = layers.Conv2D(out_planes, kernel_size=1)(fm)
    return models.Model(inputs=inputs, outputs=out, name="CPFNet")

# --- SGUNet ---
def SGUNet(input_shape=(224, 224, 3), n_classes=1):
    inputs = layers.Input(shape=input_shape)
    c1 = double_conv_block(inputs, 64)
    p1 = layers.MaxPooling2D(2)(c1)
    c2 = double_conv_block(p1, 128)
    p2 = layers.MaxPooling2D(2)(c2)
    c3 = double_conv_block(p2, 256)
    p3 = layers.MaxPooling2D(2)(c3)
    c4 = double_conv_block(p3, 512)
    p4 = layers.MaxPooling2D(2)(c4)
    c5 = double_conv_block(p4, 512)
    
    # Decoder
    up1 = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(c5)
    merge1 = layers.Concatenate(axis=-1)([c4, up1])
    x6 = double_conv_block(merge1, 256)
    
    up2 = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x6)
    merge2 = layers.Concatenate(axis=-1)([c3, up2])
    x7 = double_conv_block(merge2, 128)
    
    up3 = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x7)
    merge3 = layers.Concatenate(axis=-1)([c2, up3])
    x8 = double_conv_block(merge3, 64)
    
    up4 = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")(x8)
    merge4 = layers.Concatenate(axis=-1)([c1, up4])
    x9 = double_conv_block(merge4, 64)
    
    # Single channels
    sg1 = layers.Conv2D(1, 1)(c5)
    sg2 = layers.Conv2D(1, 1)(x6)
    sg3 = layers.Conv2D(1, 1)(x7)
    sg4 = layers.Conv2D(1, 1)(x8)
    sg5 = layers.Conv2D(1, 1)(x9)
    
    def sgu_merge_block(x1, x2):
        target_shape = ops.shape(x2)[1:3]
        x1_up = ops.image.resize(x1, target_shape, interpolation="bilinear")
        concat = layers.Concatenate(axis=-1)([x2, x1_up])
        return layers.Conv2D(1, 1)(concat)
        
    sg_up1 = sgu_merge_block(sg1, sg2)
    sg_up2 = sgu_merge_block(sg_up1, sg3)
    sg_up3 = sgu_merge_block(sg_up2, sg4)
    sg_up4 = sgu_merge_block(sg_up3, sg5)
    return models.Model(inputs=inputs, outputs=sg_up4, name="SGUNet")

# --- MTNet ---
def MTNet(input_shape=(224, 224, 3), out_ch=1):
    inputs = layers.Input(shape=input_shape)
    c1 = double_conv_block(inputs, 64)
    p1 = layers.MaxPooling2D(2)(c1)
    c2 = double_conv_block(p1, 128)
    p2 = layers.MaxPooling2D(2)(c2)
    c3 = double_conv_block(p2, 256)
    p3 = layers.MaxPooling2D(2)(c3)
    c4 = double_conv_block(p3, 512)
    p4 = layers.MaxPooling2D(2)(c4)
    c5 = double_conv_block(p4, 1024)
    
    # Thyroid branch
    up_6t = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    merge6t = layers.Concatenate(axis=-1)([up_6t, c4])
    c6t = double_conv_block(merge6t, 512)
    
    up_7t = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6t)
    merge7t = layers.Concatenate(axis=-1)([up_7t, c3])
    c7t = double_conv_block(merge7t, 256)
    
    up_8t = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7t)
    merge8t = layers.Concatenate(axis=-1)([up_8t, c2])
    c8t = double_conv_block(merge8t, 128)
    
    up_9t = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8t)
    merge9t = layers.Concatenate(axis=-1)([up_9t, c1])
    c9t = double_conv_block(merge9t, 64)
    thyroid = layers.Conv2D(out_ch, 1)(c9t)
    
    # Nodule branch
    up_6 = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    merge6 = layers.Concatenate(axis=-1)([up_6, c4])
    c6 = double_conv_block(merge6, 512)
    
    up_7 = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6)
    merge7 = layers.Concatenate(axis=-1)([up_7, c3])
    c7 = double_conv_block(merge7, 256)
    
    up_8 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7)
    merge8 = layers.Concatenate(axis=-1)([up_8, c2])
    c8 = double_conv_block(merge8, 128)
    
    up_9 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8)
    merge9 = layers.Concatenate(axis=-1)([up_9, c1])
    c9 = double_conv_block(merge9, 64)
    nodule = layers.Conv2D(out_ch, 1)(c9)
    
    return models.Model(inputs=inputs, outputs=[nodule, thyroid], name="MTNet")

def TRFENet(input_shape=(224, 224, 3), out_ch=1):
    inputs = layers.Input(shape=input_shape)
    
    c1 = double_conv_block(inputs, 64)
    p1 = layers.MaxPooling2D(2)(c1)
    c2 = double_conv_block(p1, 128)
    p2 = layers.MaxPooling2D(2)(c2)
    c3 = double_conv_block(p2, 256)
    p3 = layers.MaxPooling2D(2)(c3)
    c4 = double_conv_block(p3, 512)
    p4 = layers.MaxPooling2D(2)(c4)
    c5 = double_conv_block(p4, 1024)
    
    # Thyroid branch
    up_6t = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    merge6t = layers.Concatenate(axis=-1)([up_6t, c4])
    c6t = double_conv_block(merge6t, 512)
    
    up_7t = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6t)
    merge7t = layers.Concatenate(axis=-1)([up_7t, c3])
    c7t = double_conv_block(merge7t, 256)
    
    up_8t = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7t)
    merge8t = layers.Concatenate(axis=-1)([up_8t, c2])
    c8t = double_conv_block(merge8t, 128)
    
    up_9t = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8t)
    merge9t = layers.Concatenate(axis=-1)([up_9t, c1])
    c9t = double_conv_block(merge9t, 64)
    thyroid = layers.Conv2D(out_ch, 1)(c9t)
    
    thyroid_norm = layers.Activation("sigmoid")(thyroid)
    
    def nn_resize(tensor, scale):
        h = ops.cast(ops.shape(tensor)[1], "float32")
        w = ops.cast(ops.shape(tensor)[2], "float32")
        target_h = ops.cast(h * scale, "int32")
        target_w = ops.cast(w * scale, "int32")
        return ops.image.resize(tensor, [target_h, target_w], interpolation="nearest")
        
    c8_mask = nn_resize(thyroid_norm, 0.5)
    c7_mask = nn_resize(c8_mask, 0.5)
    c6_mask = nn_resize(c7_mask, 0.5)
    
    # Nodule branch
    up_6 = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    merge6 = layers.Concatenate(axis=-1)([up_6, c4])
    c6 = double_conv_block(merge6, 512)
    c6f = c6 * c6_mask
    c6f = c6 + c6f
    
    up_7 = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6f)
    merge7 = layers.Concatenate(axis=-1)([up_7, c3])
    c7 = double_conv_block(merge7, 256)
    c7f = c7 * c7_mask
    c7f = c7 + c7f
    
    up_8 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7f)
    merge8 = layers.Concatenate(axis=-1)([up_8, c2])
    c8 = double_conv_block(merge8, 128)
    c8f = c8 * c8_mask
    c8f = c8 + c8f
    
    up_9 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8f)
    merge9 = layers.Concatenate(axis=-1)([up_9, c1])
    c9 = double_conv_block(merge9, 64)
    nodule = layers.Conv2D(out_ch, 1)(c9)
    
    return models.Model(inputs=inputs, outputs=[nodule, thyroid], name="TRFENet")

def TRFENet1(input_shape=(224, 224, 3), out_ch=1):
    inputs = layers.Input(shape=input_shape)
    
    c1 = double_conv_block(inputs, 64)
    p1 = layers.MaxPooling2D(2)(c1)
    c2 = double_conv_block(p1, 128)
    p2 = layers.MaxPooling2D(2)(c2)
    c3 = double_conv_block(p2, 256)
    p3 = layers.MaxPooling2D(2)(c3)
    c4 = double_conv_block(p3, 512)
    p4 = layers.MaxPooling2D(2)(c4)
    c5 = double_conv_block(p4, 1024)
    
    # Thyroid branch
    up_6t = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    merge6t = layers.Concatenate(axis=-1)([up_6t, c4])
    c6t = double_conv_block(merge6t, 512)
    
    up_7t = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6t)
    merge7t = layers.Concatenate(axis=-1)([up_7t, c3])
    c7t = double_conv_block(merge7t, 256)
    
    up_8t = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7t)
    merge8t = layers.Concatenate(axis=-1)([up_8t, c2])
    c8t = double_conv_block(merge8t, 128)
    
    up_9t = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8t)
    merge9t = layers.Concatenate(axis=-1)([up_9t, c1])
    c9t = double_conv_block(merge9t, 64)
    thyroid = layers.Conv2D(out_ch, 1)(c9t)
    
    # Nodule branch (guided by intermediate thyroid decoder features)
    up_6 = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    merge6 = layers.Concatenate(axis=-1)([up_6, c4])
    c6 = double_conv_block(merge6, 512)
    c6f = c6 * c6t
    c6f = c6 + c6f
    
    up_7 = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6f)
    merge7 = layers.Concatenate(axis=-1)([up_7, c3])
    c7 = double_conv_block(merge7, 256)
    c7f = c7 * c7t
    c7f = c7 + c7f
    
    up_8 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7f)
    merge8 = layers.Concatenate(axis=-1)([up_8, c2])
    c8 = double_conv_block(merge8, 128)
    c8f = c8 * c8t
    c8f = c8 + c8f
    
    up_9 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8f)
    merge9 = layers.Concatenate(axis=-1)([up_9, c1])
    c9 = double_conv_block(merge9, 64)
    nodule = layers.Conv2D(out_ch, 1)(c9)
    
    return models.Model(inputs=inputs, outputs=[nodule, thyroid], name="TRFENet1")

def FuseDoubleConvKeras(out_ch):
    return models.Sequential([
        layers.Conv2D(out_ch, 1, padding="valid"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Conv2D(out_ch, 1, padding="valid"),
        layers.BatchNormalization(),
        layers.ReLU()
    ])

def TRFENet2(input_shape=(224, 224, 3), out_ch=1):
    inputs = layers.Input(shape=input_shape)
    
    c1 = double_conv_block(inputs, 64)
    p1 = layers.MaxPooling2D(2)(c1)
    c2 = double_conv_block(p1, 128)
    p2 = layers.MaxPooling2D(2)(c2)
    c3 = double_conv_block(p2, 256)
    p3 = layers.MaxPooling2D(2)(c3)
    c4 = double_conv_block(p3, 512)
    p4 = layers.MaxPooling2D(2)(c4)
    c5 = double_conv_block(p4, 1024)
    
    # Thyroid branch
    up_6t = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    merge6t = layers.Concatenate(axis=-1)([up_6t, c4])
    c6t = double_conv_block(merge6t, 512)
    
    up_7t = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6t)
    merge7t = layers.Concatenate(axis=-1)([up_7t, c3])
    c7t = double_conv_block(merge7t, 256)
    
    up_8t = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7t)
    merge8t = layers.Concatenate(axis=-1)([up_8t, c2])
    c8t = double_conv_block(merge8t, 128)
    
    up_9t = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8t)
    merge9t = layers.Concatenate(axis=-1)([up_9t, c1])
    c9t = double_conv_block(merge9t, 64)
    thyroid = layers.Conv2D(out_ch, 1)(c9t)
    
    # Nodule branch
    up_6 = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    merge6 = layers.Concatenate(axis=-1)([up_6, c4])
    c6 = double_conv_block(merge6, 512)
    c6f = layers.Concatenate(axis=-1)([c6, c6t])
    c6f = FuseDoubleConvKeras(512)(c6f)
    c6f = c6 + c6f
    
    up_7 = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6f)
    merge7 = layers.Concatenate(axis=-1)([up_7, c3])
    c7 = double_conv_block(merge7, 256)
    c7f = layers.Concatenate(axis=-1)([c7, c7t])
    c7f = FuseDoubleConvKeras(256)(c7f)
    c7f = c7 + c7f
    
    up_8 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7f)
    merge8 = layers.Concatenate(axis=-1)([up_8, c2])
    c8 = double_conv_block(merge8, 128)
    c8f = layers.Concatenate(axis=-1)([c8, c8t])
    c8f = FuseDoubleConvKeras(128)(c8f)
    c8f = c8 + c8f
    
    up_9 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8f)
    merge9 = layers.Concatenate(axis=-1)([up_9, c1])
    c9 = double_conv_block(merge9, 64)
    nodule = layers.Conv2D(out_ch, 1)(c9)
    
    return models.Model(inputs=inputs, outputs=[nodule, thyroid], name="TRFENet2")

# --- TRFEPLUS ---
class ClassifierKeras(layers.Layer):
    def __init__(self, n_classes, **kwargs):
        super().__init__(**kwargs)
        self.pool = layers.GlobalAveragePooling2D()
        self.fc = models.Sequential([
            layers.Dense(1024, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(rate=0.5),
            layers.Dense(512, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(rate=0.5),
            layers.Dense(n_classes)
        ])

    def call(self, x):
        x = self.pool(x)
        return self.fc(x)

class ARPGKeras(layers.Layer):
    def __init__(self, planes, oup, reduction=32, **kwargs):
        super().__init__(**kwargs)
        self.planes = planes
        self.oup = oup
        self.reduction = reduction

    def build(self, input_shape):
        mip = max(8, self.planes // self.reduction)
        self.conv1 = layers.Conv2D(mip, kernel_size=1, use_bias=False)
        self.gn1 = layers.GroupNormalization(groups=8)
        self.act = layers.LeakyReLU(0.2)
        self.conv_h = layers.Conv2D(self.oup, kernel_size=1, use_bias=False)
        self.conv_w = layers.Conv2D(self.oup, kernel_size=1, use_bias=False)

    def call(self, x):
        h = ops.shape(x)[1]
        w = ops.shape(x)[2]
        
        # Average pooling along width (axis 2) and height (axis 1)
        x_h = ops.mean(x, axis=2, keepdims=True)
        x_w = ops.mean(x, axis=1, keepdims=True)
        
        # Transpose x_w from (B, 1, W, C) to (B, W, 1, C) to concat along axis 1
        x_w_trans = ops.transpose(x_w, [0, 2, 1, 3])
        y = ops.concatenate([x_h, x_w_trans], axis=1)
        
        y = self.conv1(y)
        y = self.gn1(y)
        y = self.act(y)
        
        # Split
        x_h_out, x_w_out = ops.split(y, [h], axis=1)
        x_w_out = ops.transpose(x_w_out, [0, 2, 1, 3])
        
        a_h = ops.sigmoid(self.conv_h(x_h_out))
        a_w = ops.sigmoid(self.conv_w(x_w_out))
        return a_w * a_h

def double_conv_gn_block(x, out_ch):
    x = layers.Conv2D(out_ch, 3, padding="same")(x)
    x = layers.GroupNormalization(groups=32)(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(out_ch, 3, padding="same")(x)
    x = layers.GroupNormalization(groups=32)(x)
    x = layers.ReLU()(x)
    return x

def TRFEPLUS(input_shape=(224, 224, 3), out_ch=1):
    inputs = layers.Input(shape=input_shape)
    
    c1 = double_conv_gn_block(inputs, 64)
    p1 = layers.MaxPooling2D(2)(c1)
    c2 = double_conv_gn_block(p1, 128)
    p2 = layers.MaxPooling2D(2)(c2)
    c3 = double_conv_gn_block(p2, 256)
    p3 = layers.MaxPooling2D(2)(c3)
    c4 = double_conv_gn_block(p3, 512)
    p4 = layers.MaxPooling2D(2)(c4)
    c5 = double_conv_gn_block(p4, 1024)
    
    scale = ClassifierKeras(1)(c5)
    scale = layers.Activation("sigmoid")(scale)
    
    # Thyroid decoder
    up_6t = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    merge6t = layers.Concatenate(axis=-1)([up_6t, c4])
    c6t = double_conv_gn_block(merge6t, 512)
    
    up_7t = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6t)
    merge7t = layers.Concatenate(axis=-1)([up_7t, c3])
    c7t = double_conv_gn_block(merge7t, 256)
    
    up_8t = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7t)
    merge8t = layers.Concatenate(axis=-1)([up_8t, c2])
    c8t = double_conv_gn_block(merge8t, 128)
    
    up_9t = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8t)
    merge9t = layers.Concatenate(axis=-1)([up_9t, c1])
    c9t = double_conv_gn_block(merge9t, 64)
    thyroid = layers.Conv2D(out_ch, 1)(c9t)
    
    # Nodule decoder with ARPG
    up_6 = layers.Conv2DTranspose(512, 2, strides=2, padding="same")(c5)
    merge6 = layers.Concatenate(axis=-1)([up_6, c4])
    c6 = double_conv_gn_block(merge6, 512)
    c6f = layers.Concatenate(axis=-1)([c6, c6t])
    c6f = ARPGKeras(1024, 512)(c6f)
    c6f = c6 + c6f
    
    up_7 = layers.Conv2DTranspose(256, 2, strides=2, padding="same")(c6f)
    merge7 = layers.Concatenate(axis=-1)([up_7, c3])
    c7 = double_conv_gn_block(merge7, 256)
    c7f = layers.Concatenate(axis=-1)([c7, c7t])
    c7f = ARPGKeras(512, 256)(c7f)
    c7f = c7 + c7f
    
    up_8 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(c7f)
    merge8 = layers.Concatenate(axis=-1)([up_8, c2])
    c8 = double_conv_gn_block(merge8, 128)
    c8f = layers.Concatenate(axis=-1)([c8, c8t])
    c8f = ARPGKeras(256, 128)(c8f)
    c8f = c8 + c8f
    
    up_9 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c8f)
    merge9 = layers.Concatenate(axis=-1)([up_9, c1])
    c9 = double_conv_gn_block(merge9, 64)
    
    nodule = layers.Conv2D(32, 1)(c9)
    nodule = layers.ReLU()(nodule)
    nodule = layers.Conv2D(32, 3, padding="same")(nodule)
    nodule = layers.ReLU()(nodule)
    nodule = layers.Conv2D(out_ch, 3, padding="same")(nodule)
    
    return models.Model(inputs=inputs, outputs=[nodule, thyroid, scale], name="TRFEPLUS")

class StdConv2D(layers.Conv2D):
    def call(self, inputs):
        w = self.kernel
        mean = ops.mean(w, axis=[0, 1, 2], keepdims=True)
        var = ops.var(w, axis=[0, 1, 2], keepdims=True)
        w_standardized = (w - mean) / ops.sqrt(var + 1e-5)
        return tf.nn.conv2d(
            inputs,
            w_standardized,
            strides=self.strides,
            padding=self.padding.upper(),
            data_format="channels_last",
            dilation_rate=self.dilation_rate
        ) + (self.bias if self.use_bias else 0.0)

class PreActBottleneckKeras(layers.Layer):
    def __init__(self, cin, cout, cmid=None, stride=1, **kwargs):
        super().__init__(**kwargs)
        cmid = cmid or cout // 4
        self.gn1 = layers.GroupNormalization(groups=32, epsilon=1e-6)
        self.conv1 = StdConv2D(cmid, kernel_size=1, use_bias=False)
        self.gn2 = layers.GroupNormalization(groups=32, epsilon=1e-6)
        self.conv2 = StdConv2D(cmid, kernel_size=3, strides=stride, padding="same", use_bias=False)
        self.gn3 = layers.GroupNormalization(groups=32, epsilon=1e-6)
        self.conv3 = StdConv2D(cout, kernel_size=1, use_bias=False)
        self.relu = layers.ReLU()
        
        if stride != 1 or cin != cout:
            self.downsample = StdConv2D(cout, kernel_size=1, strides=stride, use_bias=False)
            self.gn_proj = layers.GroupNormalization(groups=cout)
        else:
            self.downsample = None

    def call(self, x):
        residual = x
        if self.downsample is not None:
            residual = self.downsample(x)
            residual = self.gn_proj(residual)
            
        y = self.relu(self.gn1(self.conv1(x)))
        y = self.relu(self.gn2(self.conv2(y)))
        y = self.gn3(self.conv3(y))
        return self.relu(residual + y)

class ResNetV2Keras(layers.Layer):
    def __init__(self, block_units, width_factor, **kwargs):
        super().__init__(**kwargs)
        width = int(64 * width_factor)
        self.width = width
        
        self.root_conv = StdConv2D(width, kernel_size=7, strides=2, padding="same", use_bias=False)
        self.root_gn = layers.GroupNormalization(groups=32, epsilon=1e-6)
        self.root_relu = layers.ReLU()
        self.maxpool = layers.MaxPooling2D(pool_size=3, strides=2, padding="valid")
        
        self.body_blocks = []
        cin = width
        # block 1
        block1 = []
        block1.append(PreActBottleneckKeras(cin=cin, cout=width*4, cmid=width))
        for _ in range(1, block_units[0]):
            block1.append(PreActBottleneckKeras(cin=width*4, cout=width*4, cmid=width))
        self.body_blocks.append(models.Sequential(block1))
        
        # block 2
        block2 = []
        block2.append(PreActBottleneckKeras(cin=width*4, cout=width*8, cmid=width*2, stride=2))
        for _ in range(1, block_units[1]):
            block2.append(PreActBottleneckKeras(cin=width*8, cout=width*8, cmid=width*2))
        self.body_blocks.append(models.Sequential(block2))
        
        # block 3
        block3 = []
        block3.append(PreActBottleneckKeras(cin=width*8, cout=width*16, cmid=width*4, stride=2))
        for _ in range(1, block_units[2]):
            block3.append(PreActBottleneckKeras(cin=width*16, cout=width*16, cmid=width*4))
        self.body_blocks.append(models.Sequential(block3))

    def call(self, x):
        features = []
        x = self.root_conv(x)
        x = self.root_gn(x)
        x = self.root_relu(x)
        features.append(x)
        
        x = self.maxpool(x)
        
        x = self.body_blocks[0](x)
        features.append(x)
        x = self.body_blocks[1](x)
        features.append(x)
        
        x = self.body_blocks[2](x)
        return x, features[::-1]

class TransformerBlockKeras(layers.Layer):
    def __init__(self, hidden_size, num_heads, mlp_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attention_norm = layers.LayerNormalization(epsilon=1e-6)
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=hidden_size // num_heads)
        self.attn_dropout = layers.Dropout(dropout_rate)
        
        self.ffn_norm = layers.LayerNormalization(epsilon=1e-6)
        self.ffn = models.Sequential([
            layers.Dense(mlp_dim, activation=ops.gelu),
            layers.Dropout(dropout_rate),
            layers.Dense(hidden_size),
            layers.Dropout(dropout_rate)
        ])

    def call(self, x):
        h = x
        x_norm = self.attention_norm(x)
        x_attn = self.attn(x_norm, x_norm)
        x_attn = self.attn_dropout(x_attn)
        x = x_attn + h
        
        h = x
        x_norm = self.ffn_norm(x)
        x_ffn = self.ffn(x_norm)
        return x_ffn + h

class EmbeddingsKeras(layers.Layer):
    def __init__(self, config, img_size, in_channels=3, **kwargs):
        super().__init__(**kwargs)
        self.config = config
        self.img_size = img_size
        
        self.hybrid = config.get("patches", {}).get("grid") is not None
        if self.hybrid:
            self.hybrid_model = ResNetV2Keras(block_units=config.resnet.num_layers, width_factor=config.resnet.width_factor)
            grid_size = config.patches.grid
            patch_size = (max(1, img_size // 16 // grid_size[0]), max(1, img_size // 16 // grid_size[1]))
            n_patches = grid_size[0] * grid_size[1]
        else:
            self.hybrid_model = None
            patch_size = config.patches.size
            n_patches = (img_size // patch_size[0]) * (img_size // patch_size[1])
        
        self.patch_embeddings = layers.Conv2D(
            filters=config.hidden_size,
            kernel_size=patch_size,
            strides=patch_size
        )
        self.n_patches = n_patches
        self.hidden_size = config.hidden_size
        self.dropout = layers.Dropout(config.transformer.dropout_rate)

    def build(self, input_shape):
        self.position_embeddings = self.add_weight(
            shape=(1, self.n_patches, self.hidden_size),
            initializer="zeros",
            trainable=True,
            name="position_embeddings"
        )

    def call(self, x):
        if self.hybrid:
            x, features = self.hybrid_model(x)
        else:
            features = None
        x = self.patch_embeddings(x)
        b = ops.shape(x)[0]
        x = ops.reshape(x, (b, self.n_patches, self.hidden_size))
        embeddings = x + self.position_embeddings
        return self.dropout(embeddings), features

    def compute_output_shape(self, input_shape):
        # Input shape: (batch, H, W, C)
        batch = input_shape[0]
        return (batch, self.n_patches, self.hidden_size)

    def compute_output_spec(self, input_spec):
        """Return a TensorSpec for the layer's output."""
        batch = input_spec.shape[0]
        return tf.TensorSpec(shape=(batch, self.n_patches, self.hidden_size), dtype=tf.float32)


class DecoderBlockTransUNet(layers.Layer):
    def __init__(self, out_channels, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = models.Sequential([
            layers.Conv2D(out_channels, kernel_size=3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU()
        ])
        self.conv2 = models.Sequential([
            layers.Conv2D(out_channels, kernel_size=3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU()
        ])
        self.up = layers.UpSampling2D(size=(2, 2), interpolation="bilinear")

    def call(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = layers.Concatenate(axis=-1)([x, skip])
        x = self.conv1(x)
        return self.conv2(x)

class DecoderCupKeras(layers.Layer):
    def __init__(self, config, **kwargs):
        super().__init__(**kwargs)
        self.config = config
        self.conv_more = models.Sequential([
            layers.Conv2D(512, kernel_size=3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU()
        ])
        
        decoder_channels = config.decoder_channels
        in_channels = [512] + list(decoder_channels[:-1])
        out_channels = decoder_channels
        
        self.blocks = []
        for i in range(len(in_channels)):
            self.blocks.append(
                DecoderBlockTransUNet(out_channels=out_channels[i])
            )

    def call(self, hidden_states, features=None):
        b = ops.shape(hidden_states)[0]
        n_patch = ops.shape(hidden_states)[1]
        h = ops.cast(ops.sqrt(ops.cast(n_patch, "float32")), "int32")
        w = h
        
        x = ops.reshape(hidden_states, (b, h, w, -1))
        x = self.conv_more(x)
        
        for i, decoder_block in enumerate(self.blocks):
            if features is not None and i < self.config.n_skip:
                skip = features[i]
            else:
                skip = None
            x = decoder_block(x, skip=skip)
        return x

def VisionTransformerKeras(config, img_size=224):
    inputs = layers.Input(shape=(img_size, img_size, 3))
    
    embeddings_layer = EmbeddingsKeras(config, img_size=img_size)
    x, features = embeddings_layer(inputs)
    
    # Transformer Encoder
    for _ in range(config.transformer.num_layers):
        x = TransformerBlockKeras(
            hidden_size=config.hidden_size,
            num_heads=config.transformer.num_heads,
            mlp_dim=config.transformer.mlp_dim,
            dropout_rate=config.transformer.dropout_rate
        )(x)
        
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    
    decoder = DecoderCupKeras(config)
    x = decoder(x, features)
    
    logits = layers.Conv2D(config.n_classes, kernel_size=3, padding="same")(x)
    return models.Model(inputs=inputs, outputs=logits, name="TransUNet")

# Config structures to mimic ml_collections dicts
class ConfigDict:
    def __init__(self, d):
        for k, v in d.items():
            if isinstance(v, dict):
                setattr(self, k, ConfigDict(v))
            else:
                setattr(self, k, v)
    def get(self, k, default=None):
        return getattr(self, k, default)

def get_r50_b16_config():
    return ConfigDict({
        "patches": {"size": (16, 16), "grid": (16, 16)},
        "hidden_size": 768,
        "transformer": {
            "mlp_dim": 3072,
            "num_heads": 12,
            "num_layers": 12,
            "attention_dropout_rate": 0.0,
            "dropout_rate": 0.1
        },
        "resnet": {
            "num_layers": (3, 4, 9),
            "width_factor": 1
        },
        "decoder_channels": (256, 128, 64, 16),
        "skip_channels": [512, 256, 64, 16],
        "n_classes": 2,
        "n_skip": 3
    })


if __name__ == '__main__':
    dummy_input = np.ones((2, 224, 224, 3), dtype=np.float32)
    print("Running shape checks on all converted Keras models:\n")
    
    # 1. Unet
    unet = Unet(input_shape=(224, 224, 3), out_ch=1)
    print("Unet output shape:", unet(dummy_input).shape)
    
    # 2. SegNet
    segnet = SegNet(input_shape=(224, 224, 3), output_channels=1)
    print("SegNet output shape:", segnet(dummy_input).shape)
    
    # 3. FCN models
    fcn32 = FCN32s(input_shape=(224, 224, 3), n_class=1)
    fcn16 = FCN16s(input_shape=(224, 224, 3), n_class=1)
    fcn8 = FCN8s(input_shape=(224, 224, 3), n_class=1)
    fcns_model = FCNs(input_shape=(224, 224, 3), n_class=1)
    print("FCN32s output shape:", fcn32(dummy_input).shape)
    print("FCN16s output shape:", fcn16(dummy_input).shape)
    print("FCN8s output shape:", fcn8(dummy_input).shape)
    print("FCNs output shape:", fcns_model(dummy_input).shape)
    
    # 4. Deeplabv3plus
    deeplab = Deeplabv3plus(input_shape=(224, 224, 3), n_classes=1, os=16, backbone_type='resnet101')
    print("Deeplabv3plus (resnet101) shape:", deeplab(dummy_input).shape)
    
    # 5. CPFNet
    cpf = CPFNet(input_shape=(224, 224, 3), out_planes=1)
    print("CPFNet output shape:", cpf(dummy_input).shape)
    
    # 6. SGUNet
    sgu = SGUNet(input_shape=(224, 224, 3), n_classes=1)
    print("SGUNet output shape:", sgu(dummy_input).shape)
    
    # 7. MTNet
    mtnet = MTNet(input_shape=(224, 224, 3), out_ch=1)
    outputs = mtnet(dummy_input)
    print("MTNet output shapes: nodule=", outputs[0].shape, "thyroid=", outputs[1].shape)
    
    # 8. TRFENet variations
    trfenet = TRFENet(input_shape=(224, 224, 3), out_ch=1)
    out_nod, out_thy = trfenet(dummy_input)
    print("TRFENet output shapes: nodule=", out_nod.shape, "thyroid=", out_thy.shape)
    
    trfenet1 = TRFENet1(input_shape=(224, 224, 3), out_ch=1)
    out_nod, out_thy = trfenet1(dummy_input)
    print("TRFENet1 output shapes: nodule=", out_nod.shape, "thyroid=", out_thy.shape)
    
    trfenet2 = TRFENet2(input_shape=(224, 224, 3), out_ch=1)
    out_nod, out_thy = trfenet2(dummy_input)
    print("TRFENet2 output shapes: nodule=", out_nod.shape, "thyroid=", out_thy.shape)
    
    trfeplus_model = TRFEPLUS(input_shape=(224, 224, 3), out_ch=1)
    out_nod, out_thy, out_scale = trfeplus_model(dummy_input)
    print("TRFEPLUS output shapes: nodule=", out_nod.shape, "thyroid=", out_thy.shape, "scale=", out_scale.shape)
    
    # 9. TransUNet
    transunet_config = get_r50_b16_config()
    transunet = VisionTransformerKeras(transunet_config, img_size=224)
    print("TransUNet output shape:", transunet(dummy_input).shape)
    print("\nAll shape checks passed successfully!")
