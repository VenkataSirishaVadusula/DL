"""
Exp7: Word embeddings for IMDB (Keras Embedding).
Run: python exp7_embeddings_imdb.py
"""
import sys
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    (x_train,y_train),(x_test,y_test) = tf.keras.datasets.imdb.load_data(num_words=10000)
    tokenizer = tf.keras.preprocessing.text.Tokenizer(num_words=10000)  # not needed but kept
    x_train = tf.keras.preprocessing.sequence.pad_sequences(x_train, maxlen=200)
    model = models.Sequential([layers.Embedding(10000, 50, input_length=200), layers.GlobalAveragePooling1D(),
                               layers.Dense(32, activation='relu'), layers.Dense(1,activation='sigmoid')])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(x_train[:5000], y_train[:5000], epochs=2, batch_size=128, validation_split=0.1)
    print("Embedding layer trained. You can extract weights via model.layers[0].get_weights()")
except Exception as e:
    print("Install tensorflow. Error:", e); sys.exit(1)
