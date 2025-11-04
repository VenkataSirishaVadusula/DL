"""
Exp3a: Reuters multi-class classification.
Exp3b: Boston (or California) housing price regression.
Run: python exp3_reuters_boston.py
"""
import sys
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    # Reuters
    (x_train,y_train),(x_test,y_test) = tf.keras.datasets.reuters.load_data(num_words=10000)
    x_train = tf.keras.preprocessing.sequence.pad_sequences(x_train, maxlen=200)
    x_test  = tf.keras.preprocessing.sequence.pad_sequences(x_test,  maxlen=200)
    model = models.Sequential([layers.Embedding(10000,32,input_length=200), layers.GlobalAveragePooling1D(),
                               layers.Dense(128,activation='relu'), layers.Dense(max(y_train)+1,activation='softmax')])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train,y_train, epochs=3, batch_size=128, validation_split=0.1)
    loss,acc = model.evaluate(x_test,y_test, verbose=0); print(f"Reuters acc: {acc:.4f}")
except Exception as e:
    print("Reuters part requires tensorflow. Error:", e)

# Boston housing regression (sklearn)
try:
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, r2_score
    try:
        from sklearn.datasets import load_boston
        data = load_boston()
        X,y = data.data, data.target
    except Exception:
        from sklearn.datasets import fetch_california_housing
        data = fetch_california_housing()
        X,y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=1)
    lr = LinearRegression(); lr.fit(X_train,y_train)
    pred = lr.predict(X_test)
    print("Regression MSE:", mean_squared_error(y_test,pred), "R2:", r2_score(y_test,pred))
except Exception as e:
    print("Install scikit-learn (pip install scikit-learn). Error:", e); sys.exit(0)
