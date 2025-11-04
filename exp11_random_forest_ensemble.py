"""
Exp11: Random Forest via scikit-learn and ensemble approximations with TensorFlow and PyTorch.
Run: python exp11_random_forest_ensemble.py
"""
import sys
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    iris = load_iris(); X,y = iris.data, iris.target
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3, random_state=1)
    rf = RandomForestClassifier(n_estimators=50, random_state=1); rf.fit(X_train,y_train)
    print("Sklearn RF accuracy:", rf.score(X_test,y_test))
except Exception as e:
    print("Install scikit-learn. Error:", e); sys.exit(1)

# TensorFlow ensemble of small MLPs (bagging)
try:
    import numpy as np, tensorflow as tf
    from tensorflow.keras import layers, models
    preds = []
    for i in range(5):
        idx = np.random.choice(len(X_train), size=len(X_train), replace=True)
        model = models.Sequential([layers.Dense(16, activation='relu', input_shape=(X.shape[1],)),
                                   layers.Dense(3, activation='softmax')])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        model.fit(X_train[idx], y_train[idx], epochs=10, batch_size=16, verbose=0)
        preds.append(model.predict(X_test))
    avg = np.mean(preds, axis=0)
    tf_preds = avg.argmax(axis=1)
    from sklearn.metrics import accuracy_score
    print("TF ensemble (bagging) accuracy:", accuracy_score(y_test, tf_preds))
except Exception as e:
    print("TensorFlow ensemble skipped (install tensorflow). Error:", e)

# PyTorch ensemble (bagging) skeleton
try:
    import torch, torch.nn as nn, torch.optim as optim
    import numpy as np
    class MLP(nn.Module):
        def __init__(self,inp,hidden=16,out=3):
            super().__init__(); self.fc1=nn.Linear(inp,hidden); self.fc2=nn.Linear(hidden,out)
        def forward(self,x): return self.fc2(torch.relu(self.fc1(x)))
    Xt = torch.tensor(X_train,dtype=torch.float32); yt = torch.tensor(y_train,dtype=torch.long)
    Xs = torch.tensor(X_test,dtype=torch.float32)
    all_preds=[]
    for i in range(3):
        idx = np.random.choice(len(X_train), len(X_train), replace=True)
        model = MLP(X.shape[1])
        opt = optim.Adam(model.parameters(), lr=0.01)
        for ep in range(30):
            model.train()
            opt.zero_grad()
            out = model(Xt[idx])
            loss = nn.CrossEntropyLoss()(out, yt[idx])
            loss.backward(); opt.step()
        model.eval(); with torch.no_grad(): out = model(Xs).numpy()
        all_preds.append(out)
    avg = sum(all_preds)/len(all_preds)
    py_preds = avg.argmax(axis=1)
    from sklearn.metrics import accuracy_score
    print("PyTorch ensemble (bagging) accuracy:", accuracy_score(y_test, py_preds))
except Exception as e:
    print("PyTorch ensemble skipped (install torch). Error:", e)
