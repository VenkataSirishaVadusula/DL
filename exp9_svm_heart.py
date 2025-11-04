"""
Exp9: SVM classification on Heart Disease dataset (UCI). Provide CSV path as argument or script uses synthetic data.
Run: python exp9_svm_heart.py [heart.csv]
"""
import sys
try:
    import pandas as pd
    from sklearn.svm import SVC
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    if len(sys.argv) > 1:
        df = pd.read_csv(sys.argv[1])
        X = df.iloc[:,:-1].values; y = df.iloc[:,-1].values
    else:
        # synthetic fallback
        from sklearn.datasets import make_classification
        X,y = make_classification(n_samples=500, n_features=13, n_informative=8, random_state=1)
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=1)
    clf = SVC(kernel='linear', probability=True)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test,pred))
    print(classification_report(y_test,pred))
except Exception as e:
    print("Install scikit-learn and pandas. Error:", e); sys.exit(1)
