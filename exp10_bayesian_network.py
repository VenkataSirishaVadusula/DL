"""
Exp10: Bayesian network for heart diagnosis.
Tries pomegranate; if not installed, uses sklearn's GaussianNB as probabilistic baseline.
Run: python exp10_bayesian_network.py [heart.csv]
"""
import sys
try:
    import pandas as pd
    try:
        from pomegranate import BayesianNetwork, DiscreteDistribution, ConditionalProbabilityTable, Node
        has_pom = True
    except Exception:
        has_pom = False
    if len(sys.argv)>1:
        df = pd.read_csv(sys.argv[1])
    else:
        from sklearn.datasets import make_classification
        X,y = make_classification(n_samples=300, n_features=6, n_informative=4, random_state=2)
        df = pd.DataFrame(X, columns=[f'F{i}' for i in range(X.shape[1])])
        df['target'] = y
    if has_pom:
        # very small illustrative BN: convert continuous -> discrete by binning
        data = df.copy()
        for c in data.columns:
            data[c] = pd.qcut(data[c], q=3, labels=False, duplicates='drop')
        model = BayesianNetwork.from_samples(data.values, algorithm='chow-liu')  # quick structure learning
        print("Learned Bayesian network (pomegranate).")
    else:
        print("pomegranate not installed: falling back to GaussianNB demonstration.")
        from sklearn.naive_bayes import GaussianNB
        X = df.iloc[:,:-1].values; y = df.iloc[:,-1].values
        from sklearn.model_selection import train_test_split
        X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2, random_state=1)
        clf = GaussianNB(); clf.fit(X_train,y_train)
        print("GaussianNB accuracy (demo):", clf.score(X_test,y_test))
except Exception as e:
    print("Install pandas and optionally pomegranate (pip install pandas pomegranate). Error:", e); sys.exit(1)
