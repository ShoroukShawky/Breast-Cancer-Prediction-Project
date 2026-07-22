from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
import numpy as np

bcn = load_breast_cancer()

X = bcn.data
y = bcn.target

clf = DecisionTreeClassifier()
clf.fit(X, y)

def predict(features):
    arr = np.asarray(features, dtype=float).flatten().reshape(1, -1)
    if arr.shape[1] != X.shape[1]:
        raise ValueError(f"Expected {X.shape[1]} features, got {arr.shape[1]}")
    prediction = clf.predict(arr)
    return bcn.target_names[prediction][0]