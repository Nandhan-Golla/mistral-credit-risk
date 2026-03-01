from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import silhouette_score, accuracy_score


import pandas as pd 

#doc = pd.read_csv("/home/hari/Core/Netrik/Dataset 2.csv")
doc = pd.read_csv("/home/hari/Core/Netrik/Dataset 1/train_u6lujuX_CVtuZ9i.csv")
frame = pd.DataFrame(doc)

print(frame.columns)
scale = StandardScaler()
encoder = OneHotEncoder()
#encoder2 = LabelEncoder()
print(frame.head())

class Data_transformer(TransformerMixin, BaseEstimator):
    def __init__(self):
        self.scale = StandardScaler()
        self.encoder = OneHotEncoder()
    
    def fit(self, X, y=None):
        self.scale.fit(X)
        self.encoder.fit(X)
        return self
    
    def transform(self, X):
        X = self.scale.transform(X)
        X = self.encoder.transform(X)
        return X

X_train, X_test, y_train, y_test = train_test_split(frame.drop("Loan_Status", axis=1), frame["Loan_Status"], test_size=0.2, random_state=42)


pipe = Pipeline([])