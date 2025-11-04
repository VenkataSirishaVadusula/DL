"""
Exp12: Boosting algorithms via scikit-learn and lightweight TF/PyTorch approximations.
Run: python exp12_boosting_ensembles.py
"""
import sys
try:
    from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    data = load_breast_cancer(); X,y = data.data, data.target
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.25, random_state=1)
    adb = AdaBoostClassifier(n_estimators=50); adb.fit(X_train,y_train)
    gbdt = GradientBoostingClassifier(n_estimators=50); gbdt.fit(X_train,y_train)
    print("AdaBoost acc:", adb.score(X_test,y_test))
    print("GradientBoosting acc:", gbdt.score(X_test,y_test))
except Exception as e:
    print("Install scikit-learn. Error:", e); sys.exit(1)

# TF: sequential weighted training of small nets (AdaBoost style, simplified)
try:
    import numpy as np, tensorflow as tf
    from tensorflow.keras import layers, models
    N = len(X_train)
    sample_weights = np.ones(N)/N
    learners = []
    learner_weights = []
    for t in range(5):
        idx = np.random.choice(N, size=N, replace=True, p=sample_weights)
        model = models.Sequential([layers.Dense(16, activation='relu', input_shape=(X.shape[1],)),
                                   layers.Dense(1, activation='sigmoid')])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        model.fit(X_train[idx], y_train[idx], epochs=10, batch_size=32, verbose=0)
        preds = (model.predict(X_train).flatten() > 0.5).astype(int)
        err = np.sum(sample_weights * (preds != y_train))
        if err >= 0.5: break
        alpha = 0.5 * np.log((1-err)/max(err,1e-10))
        sample_weights *= np.exp(-alpha * (2*y_train-1) * (2*preds-1))
        sample_weights /= sample_weights.sum()
        learners.append(model); learner_weights.append(alpha)
    # ensemble predict
    agg = np.zeros(len(X_test))
    for alpha, m in zip(learner_weights, learners):
        agg += alpha * (m.predict(X_test).flatten() > 0.5)
    final = (agg > 0).astype(int)
    from sklearn.metrics import accuracy_score
    print("TF-boosting approx acc:", accuracy_score(y_test, final))
except Exception as e:
    print("TF boosting skipped (install tensorflow). Error:", e)

# PyTorch: similar skeleton would be implemented analogously (skipped if torch not available)
try:
    import torch
    print("PyTorch boosting skeleton omitted for brevity; follow TF pattern with sample weights and small nets.")
except Exception:
    pass
