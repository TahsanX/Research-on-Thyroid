import numpy as np
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras import layers, models, ops

# Import all models from the converted module
from trfenet_keras_models import (
    Unet, SegNet, FCN32s, FCN16s, FCN8s, FCNs,
    Deeplabv3plus, CPFNet, SGUNet, MTNet,
    TRFENet, TRFENet1, TRFENet2, TRFEPLUS,
    VisionTransformerKeras, get_r50_b16_config
)

print("TensorFlow version:", tf.__version__)
print("Keras version:", keras.__version__)

# Dummy input for shape testing
dummy_input = np.ones((2, 224, 224, 3), dtype=np.float32)
print("\nRunning shape checks on all imported Keras models:\n")

# Helper to safely evaluate a model and report shape or error
def safe_print(name, model_class, *args, **kwargs):
    def run_check(input_data):
        try:
            model = model_class(*args, **kwargs)
            out = model(input_data)
            # Some models return multiple outputs
            if isinstance(out, (list, tuple)):
                shapes = [o.shape for o in out]
                print(f"{name} output shapes:", shapes)
            else:
                print(f"{name} output shape:", out.shape)
        except Exception as e:
            print(f"{name} raised an error:\n{e}\n")
    return run_check

# 1. Unet
safe_print("1. Unet", Unet, input_shape=(224, 224, 3), out_ch=1)(dummy_input)

# 2. SegNet – may fail due to Argmax unpooling; handle gracefully
safe_print("2. SegNet", SegNet, input_shape=(224, 224, 3), output_channels=1)(dummy_input)

# 3. FCN variants
safe_print("3a. FCN32s", FCN32s, input_shape=(224, 224, 3), n_class=1)(dummy_input)
safe_print("3b. FCN16s", FCN16s, input_shape=(224, 224, 3), n_class=1)(dummy_input)
safe_print("3c. FCN8s", FCN8s, input_shape=(224, 224, 3), n_class=1)(dummy_input)
safe_print("3d. FCNs", FCNs, input_shape=(224, 224, 3), n_class=1)(dummy_input)

# 4. Deeplabv3plus (ResNet101 backbone)
safe_print("4. Deeplabv3plus", Deeplabv3plus, input_shape=(224, 224, 3), n_classes=1, os=16, backbone_type='resnet101')(dummy_input)

# 5. CPFNet
safe_print("5. CPFNet", CPFNet, input_shape=(224, 224, 3), out_planes=1)(dummy_input)

# 6. SGUNet
safe_print("6. SGUNet", SGUNet, input_shape=(224, 224, 3), n_classes=1)(dummy_input)

# 7. MTNet (returns two outputs)
safe_print("7. MTNet", MTNet, input_shape=(224, 224, 3), out_ch=1)(dummy_input)

# 8. TRFENet family
safe_print("8a. TRFENet", TRFENet, input_shape=(224, 224, 3), out_ch=1)(dummy_input)
safe_print("8b. TRFENet1", TRFENet1, input_shape=(224, 224, 3), out_ch=1)(dummy_input)
safe_print("8c. TRFENet2", TRFENet2, input_shape=(224, 224, 3), out_ch=1)(dummy_input)
safe_print("8d. TRFEPLUS", TRFEPLUS, input_shape=(224, 224, 3), out_ch=1)(dummy_input)

# 9. TransUNet (Vision Transformer hybrid)
config = get_r50_b16_config()
safe_print("9. TransUNet", VisionTransformerKeras, config, img_size=224)(dummy_input)

print("\nAll shape checks completed.")
