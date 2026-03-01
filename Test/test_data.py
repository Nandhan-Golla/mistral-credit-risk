import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AffinityPropagation
from sklearn.preprocessing import StandardScaler, LabelEncoder

# 1. Load your data
# Update the path if necessary
file_path = "/home/hari/Core/Netrik/Dataset 1/train_u6lujuX_CVtuZ9i.csv"
df = pd.read_csv(file_path)

# 2. Preprocessing
# Drop Loan_ID as it is a unique string and not a feature for clustering
df_encoded = df.drop(columns=['Loan_ID']).copy()

# Handle 'Dependents' specifically: convert '3+' to 3 and make it numeric
df_encoded['Dependents'] = df_encoded['Dependents'].replace('3+', 3).astype(float)

# Convert remaining text columns to numbers
le = LabelEncoder()
categorical_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']

for col in categorical_cols:
    # Fill NaN with 'Unknown' before encoding to avoid errors
    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))

# Fix the TypeError: Calculate mean only for numeric columns
df_encoded = df_encoded.fillna(df_encoded.mean(numeric_only=True))

# 3. Scaling (Crucial for Affinity Propagation)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_encoded)

# 4. Fit Affinity Propagation
# 'preference' controls the number of clusters. Adjust if it finds too many.
af = AffinityPropagation(preference=-50, random_state=42, max_iter=500).fit(X_scaled)
df['Cluster'] = af.labels_
cluster_centers_indices = af.cluster_centers_indices_
n_clusters = len(cluster_centers_indices)

print(f"Number of clusters found: {n_clusters}")

# 5. Map Clusters to Risk Levels (High, Med, Low)
# Logic: High Credit History + High Income = Low Risk
cluster_stats = df.groupby('Cluster').agg({
    'Credit_History': 'mean', 
    'ApplicantIncome': 'mean'
}).sort_values(by=['Credit_History', 'ApplicantIncome'], ascending=False)

# Define the mapping based on the sorted order
risk_mapping = {}
if n_clusters >= 3:
    risk_mapping[cluster_stats.index[0]] = 'Low Risk'
    risk_mapping[cluster_stats.index[-1]] = 'High Risk'
    # Everything in between is Medium
    for i in range(1, n_clusters - 1):
        risk_mapping[cluster_stats.index[i]] = 'Medium Risk'
else:
    # Fallback if only 2 clusters are found
    risk_mapping[cluster_stats.index[0]] = 'Low Risk'
    if n_clusters > 1:
        risk_mapping[cluster_stats.index[1]] = 'High Risk'

df['Risk_Level'] = df['Cluster'].map(risk_mapping)

# 6. Visualization
plt.figure(figsize=(12, 7))
colors = {'Low Risk': 'green', 'Medium Risk': 'orange', 'High Risk': 'red'}

for risk_type in ['Low Risk', 'Medium Risk', 'High Risk']:
    mask = df['Risk_Level'] == risk_type
    if mask.any():
        plt.scatter(
            df.loc[mask, 'ApplicantIncome'], 
            df.loc[mask, 'LoanAmount'], 
            label=risk_type, 
            color=colors[risk_type],
            alpha=0.6,
            edgecolors='w'
        )

plt.xlabel('Applicant Income')
plt.ylabel('Loan Amount')
plt.title(f'Loan Risk Segmentation (Affinity Propagation)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# Final output check
print("\nSample Output with Risk Levels:")
print(df[['ApplicantIncome', 'LoanAmount', 'Credit_History', 'Risk_Level']].head(10))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import AffinityPropagation
from sklearn import metrics

# --- 1. Custom Transformer for Loan Data ---
class LoanDataTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.label_encoders = {}
        self.categorical_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']
        self.numeric_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History', 'Dependents']

    def fit(self, X, y=None):
        X_copy = X.copy()
        # Handle 'Dependents' string conversion before fitting encoders
        if 'Dependents' in X_copy.columns:
            X_copy['Dependents'] = X_copy['Dependents'].replace('3+', 3).astype(float)
        
        for col in self.categorical_cols:
            if col in X_copy.columns:
                le = LabelEncoder()
                # Use astype(str) to handle potential NaNs during fitting
                le.fit(X_copy[col].astype(str))
                self.label_encoders[col] = le
        return self

    def transform(self, X):
        # Drop ID if it exists, as it's not a feature
        X_copy = X.drop(columns=['Loan_ID'], errors='ignore').copy()
        
        # 1. Clean Dependents
        if 'Dependents' in X_copy.columns:
            X_copy['Dependents'] = X_copy['Dependents'].replace('3+', 3).astype(float)
        
        # 2. Apply Label Encoding
        for col, le in self.label_encoders.items():
            if col in X_copy.columns:
                X_copy[col] = le.transform(X_copy[col].astype(str))
            
        # 3. Fill Missing Values (Numeric Only to avoid TypeErrors)
        # Using the mean of the current dataframe (Standard practice for clustering)
        X_copy = X_copy.fillna(X_copy.mean(numeric_only=True))
        
        return X_copy

# --- 2. Load and Process Training Data ---
train_path = "/home/hari/Core/Netrik/Dataset 1/train_u6lujuX_CVtuZ9i.csv"
df_train = pd.read_csv(train_path)

# Initialize and Fit Pipeline
pipe = Pipeline([
    ('transformer', LoanDataTransformer()),
    ('scaler', StandardScaler())
])

X_train_scaled = pipe.fit_transform(df_train)

# --- 3. Fit Affinity Propagation ---
# Preference -50 is a good starting point to avoid 50+ tiny clusters
af = AffinityPropagation(preference=-50, random_state=42).fit(X_train_scaled)
df_train['Cluster'] = af.labels_
n_clusters = len(af.cluster_centers_indices_)

# --- 4. Evaluate Metrics ---
print(f"--- Clustering Results (Found {n_clusters} clusters) ---")
print(f"Silhouette Score: {metrics.silhouette_score(X_train_scaled, af.labels_):.3f}")
print(f"Calinski-Harabasz: {metrics.calinski_harabasz_score(X_train_scaled, af.labels_):.3f}")
print(f"Davies-Bouldin: {metrics.davies_bouldin_score(X_train_scaled, af.labels_):.3f}")

# --- 5. Risk Level Mapping Logic ---
# High Credit History + High Income = Low Risk
cluster_stats = df_train.groupby('Cluster').agg({
    'Credit_History': 'mean', 
    'ApplicantIncome': 'mean'
}).sort_values(by=['Credit_History', 'ApplicantIncome'], ascending=False)

risk_mapping = {}
risk_labels = ['Low Risk', 'Medium Risk', 'High Risk']

# Map the sorted clusters to risk tiers
for i, cluster_idx in enumerate(cluster_stats.index):
    if i == 0:
        risk_mapping[cluster_idx] = 'Low Risk'
    elif i == len(cluster_stats) - 1:
        risk_mapping[cluster_idx] = 'High Risk'
    else:
        risk_mapping[cluster_idx] = 'Medium Risk'

df_train['Risk_Level'] = df_train['Cluster'].map(risk_mapping)

# --- 6. Visualizing the Clusters ---
plt.figure(figsize=(10, 6))
colors = {'Low Risk': '#2ecc71', 'Medium Risk': '#f1c40f', 'High Risk': '#e74c3c'}

for risk in ['Low Risk', 'Medium Risk', 'High Risk']:
    subset = df_train[df_train['Risk_Level'] == risk]
    plt.scatter(subset['ApplicantIncome'], subset['LoanAmount'], 
                label=risk, color=colors[risk], alpha=0.6, edgecolors='w')

plt.title(f"Affinity Propagation Risk Segments ({n_clusters} Clusters)")
plt.xlabel("Applicant Income")
plt.ylabel("Loan Amount")
plt.legend()
plt.show()

print("\nFirst 5 rows with Risk Assessment:")
print(df_train[['ApplicantIncome', 'LoanAmount', 'Credit_History', 'Risk_Level']].head())


test_path = "/home/hari/Core/Netrik/Dataset 1/test_Y3wMue5_791.csv" # Update path as needed
df_test = pd.read_csv(test_path)

# 2. Transform the Test Data using the Pipeline
# This automatically handles Loan_ID, 3+ Dependents, and Scaling
X_test_scaled = pipe.transform(df_test)

# 3. Predict Clusters using the trained Affinity Propagation model
test_clusters = af.predict(X_test_scaled)
df_test['Cluster'] = test_clusters

# 4. Map Clusters to Risk Levels (using the mapping from training)
df_test['Risk_Level'] = df_test['Cluster'].map(risk_mapping)

# 5. Handle any potential 'New' clusters or NaNs 
# (If a point is too far from any exemplar, it might need a default)
df_test['Risk_Level'] = df_test['Risk_Level'].fillna('High Risk')

# 6. Save Results
output_path = "/home/hari/Core/Netrik/Dataset 1/test_predictions.csv"
df_test[['Loan_ID', 'ApplicantIncome', 'Credit_History', 'Risk_Level']].to_csv(output_path, index=False)

print(f"Test predictions saved to: {output_path}")
print("\nTest Risk Distribution:")
print(df_test['Risk_Level'].value_counts())

# 7. Quick Check on first 5 test results
print("\nSample Test Results:")
print(df_test[['Loan_ID', 'Risk_Level']].head())