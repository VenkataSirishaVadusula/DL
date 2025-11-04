"""
Exp1: Multilayer Perceptron for MNIST classification (Keras).
Run: python exp1_mlp_mnist.py
"""
import sys
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    (x_train,y_train),(x_test,y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.reshape(-1,28*28).astype('float32')/255.0
    x_test  = x_test.reshape(-1,28*28).astype('float32')/255.0
    model = models.Sequential([
        layers.Input(shape=(28*28,)),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(256, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1)
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {acc:.4f}")
except Exception as e:
    print("Please install tensorflow (pip install tensorflow). Error:", e)
    sys.exit(1)
