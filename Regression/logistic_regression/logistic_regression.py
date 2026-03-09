import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore') # This hides annoying red warning text in the terminal

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression #LogisticRegression: The specific AI algorithm we use to predict Yes/No categories.
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss #log_loss: A new grading system we use to see how well our classification model performed.

print("Starting Logistic Regression Classification...\n")

# Load Data from URL
url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%203/data/ChurnData.csv"
churn_df = pd.read_csv(url)

print("--- Step 2: Data Loaded ---")
print(churn_df.head())

#Data preprocessing

# 1. Keep only the columns we want to use
churn_df = churn_df[['tenure', 'age', 'address', 'income', 'ed', 'employ', 'equip', 'churn']]

# 2. Change the target data type to an integer
churn_df['churn'] = churn_df['churn'].astype('int')#astype('int'): The original dataset might have the churn column saved as a decimal (like 1.0 or 0.0). Scikit-learn classification algorithms strictly require the target data type to be an integer (whole numbers like 1 or 0).

print("\n--- Step 3: Cleaned Data Sample ---")
print(churn_df.head())

# Convert the Pandas dataframe into pure NumPy number arrays
X = np.asarray(churn_df[['tenure', 'age', 'address', 'income', 'ed', 'employ', 'equip']])
y = np.asarray(churn_df['churn'])

#   standardize 

X_norm = StandardScaler().fit(X).transform(X)#StandardScaler():: It is the norm to standardize or normalize datasets so all features are on the same scale. This helps the machine learning model learn faster and increases its performance.

X_train, X_test, y_train, y_test = train_test_split(X_norm, y, test_size=0.2, random_state=4)

print("\n--- Step 6: Data Split ---")
print(f"Training on {len(X_train)} rows. Testing on {len(X_test)} rows.")

LR = LogisticRegression().fit(X_train, y_train)#Model,.fit(): Fitting (or training) gives us a model that has now learnt from the training data and can be used to predict the output.

#   Make Predictions

# 1. Hard Predictions (Guesses exactly 1 or 0)
yhat = LR.predict(X_test)

# 2. Probability Predictions (How confident is it?)
yhat_prob = LR.predict_proba(X_test)#predict_proba(): Gives you the probability of each class. The first column is the probability of belonging to class 0 (stay), and the second column is class 1 (leave).

print("\n--- Step 8: Predictions ---")
print("First 5 Hard Guesses (1=Leave, 0=Stay):", yhat[0:5])
print("First 5 Probabilities [Chance of 0, Chance of 1]:\n", yhat_prob[0:5])

#   Visualize the Math

print("\nOpening Coefficient Graph. Close window to finish...")

# Match the math coefficients to the column names
column_names = churn_df.columns[:-1]
coefficients = pd.Series(LR.coef_[0], index=column_names)

# Plot a horizontal bar chart
coefficients.sort_values().plot(kind='barh')
plt.title("Feature Coefficients in Logistic Regression Churn Model")
plt.xlabel("Coefficient Value")
plt.show() # SCRIPT PAUSES HERE

#   Evaluate the Model (Log Loss)

print("\n--- Step 10: Final Evaluation ---")
loss = log_loss(y_test, yhat_prob)

print("Log Loss Score:", loss)
print("Pipeline Finished!")

""" Log loss (Logarithmic loss): Also known as Binary Cross entropy loss. It generates a loss value based on the class-wise prediction probabilities and the actual class labels.

Lower is better: The lower the log loss value, the better the model is considered to be."""

