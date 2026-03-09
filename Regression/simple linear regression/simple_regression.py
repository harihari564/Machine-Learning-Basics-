import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%202/data/FuelConsumptionCo2.csv"
df = pd.read_csv(url)

print("--- Step 2: Sample of the Data ---")
print(df.sample(5))
print("\n--- Step 3: Data Description ---")
print(df.describe())
cdf = df[['ENGINESIZE','CYLINDERS','FUELCONSUMPTION_COMB','CO2EMISSIONS']]
#cdf: We are creating a brand new table. It only has 4 columns now. We use double brackets [[ ]] when selecting multiple columns.

print("\n--- Step 4: Selected Features Sample ---")
print(cdf.sample(9))
#hist(): A histogram counts how many items fall into a range. For example, it counts how many cars have 4 cylinders vs 6 cylinders and draws bars to show you.
#plt.show(): This tells Python "Open a window and draw the graph now.
viz = cdf[['CYLINDERS','ENGINESIZE','FUELCONSUMPTION_COMB','CO2EMISSIONS']]
viz.hist()
plt.show()
#scatter(): Draws dots on a graph. cdf.ENGINESIZE is the X-axis (bottom), and cdf.CO2EMISSIONS is the Y-axis (left side).
#If the dots look like they are forming a diagonal line going up, it means "bigger engines = more CO2". This means Linear Regression is the perfect tool to use.
plt.scatter(cdf.ENGINESIZE, cdf.CO2EMISSIONS, color='blue')
plt.xlabel("Engine size")
plt.ylabel("Emission")
plt.show()

#X: The input feature (Engine Size).
#y: The target label we want to guess (CO2).
# .to_numpy(): Scikit-learn (the AI brain) doesn't like Pandas tables. This command strips away the table formatting and just leaves pure numbers

X = cdf.ENGINESIZE.to_numpy()
y = cdf.CO2EMISSIONS.to_numpy()

#Create Train and Test Datasets

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n--- Step 8: Data Shapes ---")
print(type(X_train), np.shape(X_train), np.shape(X_test))

#test_size=0.2: Means 20% of the cars are hidden away for testing. 80% are used for training.

#random_state=42: Shuffles the cars randomly. Using the number 42 just ensures that every time you run the script, it shuffles them the exact same way so your results don't randomly change.

#Build and Train the Model

from sklearn import linear_model

# create a model object
regr = linear_model.LinearRegression()

# train the model on the training data
regr.fit(X_train.reshape(-1, 1), y_train) #.fit(): Tells the brain to look at the training dots and find the math equation for a line that cuts perfectly through the middle of them
#.reshape(-1, 1): The brain requires the X data to be a vertical column, not a flat list. Reshape fixes this.

# Print the coefficients
print("\n--- Step 9: Model Parameters ---")
print('Coefficients: ', regr.coef_[0])
print('Intercept: ', regr.intercept_)#coef_ and intercept_: The model just found $m$ and $b$ for the equation $y = mx + b$.

#visualize model output

plt.scatter(X_train, y_train, color='blue')
plt.plot(X_train, regr.coef_[0]*X_train + regr.intercept_, '-r') #plt.plot(...): We tell the computer to draw a red line ('-r'). To draw it, we give it our $X$ data, and then we give it the exact math equation the brain just learned: (m * X) + b
plt.xlabel("Engine size")
plt.ylabel("Emission")
plt.show()

#Model Evaluation

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Use the predict method to make test predictions
y_pred = regr.predict(X_test.reshape(-1, 1))

print("\n--- Step 11: Final Evaluation ---")
print("Mean absolute error: %.2f" % mean_absolute_error(y_test, y_pred))
print("Mean squared error: %.2f" % mean_squared_error(y_test, y_pred))
print("Root mean squared error: %.2f" % np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2-score: %.2f" % r2_score(y_test, y_pred))

"""y_pred: We hand the model the X_test (unseen engine sizes). The model spits out y_pred (what it predicts the CO2 will be).

Mean Absolute Error: On average, how many grams of CO2 was the model's guess wrong by?

R2-score: This is the ultimate grade. 1.0 is a perfect 100% score. 0.0 means the model learned absolutely nothing. """