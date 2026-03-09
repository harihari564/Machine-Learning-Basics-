#health data to predict a person's obesity risk leveL

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore') # Hides red warning text

from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsOneClassifier
from sklearn.metrics import accuracy_score

print("Starting Multi-Class Classification Pipeline...\n")

file_path = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/GkDzb7bWrtvGXdPOfk6CIg/Obesity-level-prediction-dataset.csv"
data = pd.read_csv(file_path)

print("--- Step 2: Data Loaded ---")
print(data.head(3))

#Exploratory Data Analysis (EDA)

print("\nOpening Target Distribution Graph. Close window to continue...")

# Use Seaborn to quickly count and graph the categories
sns.countplot(y='NObeyesdad', data=data)
plt.title('Distribution of Obesity Levels')
plt.show() # SCRIPT PAUSES HERE

#Class Balance: When the graph pops up, you will see that the bars are all roughly the same length. This means the dataset is "balanced". If one bar was massive and the others were tiny, the AI would become biased and just guess the massive bar every time

#   Feature Scaling

print("\n--- Step 4: Scaling Number Data ---")
# 1. Find all columns that have continuous numbers (floats)
continuous_columns = data.select_dtypes(include=['float64']).columns.tolist()

# 2. Scale them using StandardScaler
scaler = StandardScaler()
scaled_features = scaler.fit_transform(data[continuous_columns])

# 3. Put the scaled numbers back into a dataframe
scaled_df = pd.DataFrame(scaled_features, columns=scaler.get_feature_names_out(continuous_columns))

# 4. Swap out the old unscaled numbers for our new scaled numbers
scaled_data = pd.concat([data.drop(columns=continuous_columns), scaled_df], axis=1)
print("Scaling complete.")

# One-Hot Encoding

print("--- Step 5: One-Hot Encoding Word Data ---")
# 1. Find all columns that have words/categories (objects)
categorical_columns = scaled_data.select_dtypes(include=['object']).columns.tolist()
categorical_columns.remove('NObeyesdad') # We don't want to change our final answers yet!

# 2. Apply One-Hot Encoding
encoder = OneHotEncoder(sparse_output=False, drop='first')
encoded_features = encoder.fit_transform(scaled_data[categorical_columns])

# 3. Put the new 1s and 0s into a dataframe
encoded_df = pd.DataFrame(encoded_features, columns=encoder.get_feature_names_out(categorical_columns))

# 4. Swap the old word columns for our new 1s and 0s
prepped_data = pd.concat([scaled_data.drop(columns=categorical_columns), encoded_df], axis=1)
print(f"Data prepped! We now have {len(prepped_data.columns)} columns.")

#One-Hot Encoding: It takes a column like Gender and splits it. If someone is Male, their Gender_Male column becomes a 1, and their Gender_Female column becomes a 0. It turns words into pure binary code for the machine.

#Encode the Target and Split the Data

# Change the target categories into simple number codes
prepped_data['NObeyesdad'] = prepped_data['NObeyesdad'].astype('category').cat.codes

# Separate X (Inputs) and y (Answers)
X = prepped_data.drop('NObeyesdad', axis=1)
y = prepped_data['NObeyesdad']

# Split 80% train, 20% test
# stratify=y ensures the 80/20 split keeps the exact same ratio of obesity categories!
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("\n--- Step 6: Data Split Complete ---")

#   Strategy 1: One-vs-All (OvA)

#How does Logistic Regression choose between 7 categories?

#In One-vs-All, the AI builds 7 different models. Model 1 asks: "Is this person 'Normal Weight', or are they literally anything else?" Model 2 asks: "Is this person 'Obesity Type 1', or anything else?" It picks whichever model is the most confident.
print("\n--- Step 7: Training One-vs-All (OvA) Model ---")
# We now wrap the standard LogisticRegression brain inside a OneVsRestClassifier
model_ova = OneVsRestClassifier(LogisticRegression(max_iter=1000))
model_ova.fit(X_train, y_train)

# Predict and Grade
y_pred_ova = model_ova.predict(X_test)
print(f"OvA Accuracy: {np.round(100*accuracy_score(y_test, y_pred_ova),2)}%")

#   One-vs-One (OvO)

#In One-vs-One, the AI builds a tiny model for every single pair of categories. Model 1 asks: "Normal Weight vs Obesity Type 1". Model 2 asks "Normal Weight vs Overweight". It runs all these mini-models and they "vote" to decide the final winner.

print("\n--- Step 8: Training One-vs-One (OvO) Model ---")
# We wrap our LogisticRegression brain inside a OneVsOneClassifier tool
model_ovo = OneVsOneClassifier(LogisticRegression(max_iter=1000))
model_ovo.fit(X_train, y_train)

# Predict and Grade
y_pred_ovo = model_ovo.predict(X_test)
print(f"OvO Accuracy: {np.round(100*accuracy_score(y_test, y_pred_ovo),2)}%")
print("\nPipeline Finished!")

