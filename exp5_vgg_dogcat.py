"""
Exp5a: Pretrained VGG16 feature extraction.
Exp5b: Simple CNN (skeleton) for Dogs vs Cats - use local dataset arranged in train/validation folders.
Run: python exp5_vgg_dogcat.py
"""
import sys
try:
    import tensorflow as tf
    from tensorflow.keras.applications import VGG16, vgg16
    from tensorflow.keras import layers, models
    import numpy as np
    # VGG16 feature extraction example (single image random demo)
    base = VGG16(weights='imagenet', include_top=False, input_shape=(224,224,3))
    dummy = np.random.rand(1,224,224,3)*255.0
    feats = base.predict(vgg16.preprocess_input(dummy))
    print("VGG16 features shape:", feats.shape)
    # Skeleton for Cats vs Dogs: user should prepare directories and use ImageDataGenerator.flow_from_directory
    print("For Dogs vs Cats: build CNN, use ImageDataGenerator and flow_from_directory to train on your dataset.")
except Exception as e:
    print("Install tensorflow (pip install tensorflow). Error:", e); sys.exit(1)
