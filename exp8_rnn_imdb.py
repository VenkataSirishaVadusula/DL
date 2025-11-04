"""
Exp8: RNN (LSTM) for IMDB classification
Run: python exp8_rnn_imdb.py
"""
import sys
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    (x_train,y_train),(x_test,y_test) = tf.keras.datasets.imdb.load_data(num_words=10000)
    x_train = tf.keras.preprocessing.sequence.pad_sequences(x_train, maxlen=200)
    x_test  = tf.keras.preprocessing.sequence.pad_sequences(x_test,  maxlen=200)
    model = models.Sequential([
        layers.Embedding(10000, 64, input_length=200),
        layers.Bidirectional(layers.LSTM(64)),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(x_train[:10000], y_train[:10000], epochs=2, batch_size=128, validation_split=0.1)
    print("Eval:", model.evaluate(x_test[:5000], y_test[:5000], verbose=0))
except Exception as e:
    print("Install tensorflow. Error:", e); sys.exit(1)
