"""
Exp2: Binary sentiment classification on IMDB (Keras).
Run: python exp2_nn_imdb.py
"""
import sys
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, preprocessing
    (x_train,y_train),(x_test,y_test) = tf.keras.datasets.imdb.load_data(num_words=10000)
    x_train = tf.keras.preprocessing.sequence.pad_sequences(x_train, maxlen=200)
    x_test  = tf.keras.preprocessing.sequence.pad_sequences(x_test,  maxlen=200)
    model = models.Sequential([
        layers.Embedding(input_dim=10000, output_dim=32, input_length=200),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, epochs=3, batch_size=128, validation_split=0.1)
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"IMDB test accuracy: {acc:.4f}")
except Exception as e:
    print("Install tensorflow: pip install tensorflow. Error:", e); sys.exit(1)
