import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import preprocessing # NEW: Used for scaling data

print("Starting Multiple Linear Regression Pipeline...\n")

url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%202/data/FuelConsumptionCo2.csv"
df = pd.read_csv(url)

print("--- Step 2: Data Loaded ---")
print(df.sample(3))

# Drop categorical (word) columns and useless columns.(Math models cannot calculate words. We need to drop columns with words (like Car Make or Model), and columns that don't change (like MODELYEAR, which is 2014 for every car).)
df = df.drop(['MODELYEAR', 'MAKE', 'MODEL', 'VEHICLECLASS', 'TRANSMISSION', 'FUELTYPE'], axis=1) #axis=1: Tells Pandas to drop columns. If we used axis=0, it would try to drop rows

print("\n--- Step 3: Cleaned Data Overview ---")
print(df.head(3))

print("\n--- Step 4: Correlation Matrix ---")
print(df.corr()) #df.corr(): Prints a math grid. It scores how closely related variables are from -1.0 to 1.0.

# Based on the correlation math, we drop redundant columns
df = df.drop(['CYLINDERS', 'FUELCONSUMPTION_CITY', 'FUELCONSUMPTION_HWY', 'FUELCONSUMPTION_COMB'], axis=1)

print("\n--- Remaining Final Features ---")
print(df.head(5))

#VISUALIZING MULTIPLE FEATURES
print("\nOpening Scatter Matrix. Close the window to continue...")
axes = pd.plotting.scatter_matrix(df, alpha=0.2) #scatter_matrix: Draws a grid of scatter plots for every variable against every other variable

# Rotate labels so they fit on the screen
for ax in axes.flatten():
    ax.xaxis.label.set_rotation(90)
    ax.yaxis.label.set_rotation(0)
    ax.yaxis.label.set_ha('right')

plt.tight_layout()
plt.gcf().subplots_adjust(wspace=0, hspace=0)
plt.show() # SCRIPT PAUSES HERE

#  EXTRACT X AND Y

# df.iloc[:, [rows, columns]]
# Columns 0 and 1 are Engine Size and MPG. Column 2 is CO2.
X = df.iloc[:, [0,1]].to_numpy() 
y = df.iloc[:, [2]].to_numpy()

#.iloc: Stands for "integer location". It lets you slice the table using number indexes instead of column names. [:, [0,1]] means "give me ALL rows :, and only columns 0 and 1"

#   Standardize the Data
#Engine sizes are small numbers (2.0, 3.5). MPG are big numbers (20, 50). If we don't fix this, the AI might think MPG is more important simply because the numbers are bigger.
#step 7
std_scaler = preprocessing.StandardScaler()
X_std = std_scaler.fit_transform(X) #StandardScaler: This mathematically squishes all your columns so they have a mean of 0 and a similar spread. This puts Engine Size and MPG on a perfectly level playing field for the AI.

print("\n--- Step 7: Standardized Data ---")
print(pd.DataFrame(X_std).describe().round(2))

#Split, Build, and Train

from sklearn.model_selection import train_test_split
from sklearn import linear_model

# Split 80/20
X_train, X_test, y_train, y_test = train_test_split(X_std, y, test_size=0.2, random_state=42)

# Train the model
regressor = linear_model.LinearRegression()
regressor.fit(X_train, y_train) 

# Print the parameters
coef_ = regressor.coef_
intercept_ = regressor.intercept_
print('\n--- Step 8: Standardized Coefficients ---')
print('Coefficients:', coef_)
print('Intercept:', intercept_)

#Un-standardize the Math

#Because we squished our data in Step 7, the math equation the model learned is in "squished space." We want to translate it back to real-world numbers (actual Liters and actual MPG).

# Get the scaler's original math
means_ = std_scaler.mean_
std_devs_ = np.sqrt(std_scaler.var_)

# Translate back to real world numbers
coef_original = coef_ / std_devs_
intercept_original = intercept_ - np.sum((means_ * coef_) / std_devs_)

print('\n--- Step 9: Real-World Coefficients ---')
print('Coefficients:', coef_original)
print('Intercept:', intercept_original)

#   VISUALIZE 3D
print("\nOpening 3D Plot. Close the window to see 2D slices...")
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Un-standardize test data for plotting
X_test_unscaled = std_scaler.inverse_transform(X_test)
X1 = X_test_unscaled[:, 0]
X2 = X_test_unscaled[:, 1]

# Make the flat grid (plane)
x1_surf, x2_surf = np.meshgrid(np.linspace(X1.min(), X1.max(), 100), np.linspace(X2.min(), X2.max(), 100))
y_surf = intercept_original + coef_original[0,0] * x1_surf + coef_original[0,1] * x2_surf

# Plot dots and plane
ax.scatter(X1, X2, y_test, color='blue', label='Actual Data')
ax.plot_surface(x1_surf, x2_surf, y_surf, color='red', alpha=0.3, label='Regression Plane')

ax.set_xlabel('ENGINE SIZE')
ax.set_ylabel('MPG')
ax.set_zlabel('CO2 Emissions')
ax.set_title('Multiple Linear Regression')
plt.show() # SCRIPT PAUSES HERE

#   The 2D Slice Exercise

print("\nOpening 2D Slice. Close to finish.")
# Exercise 2 & 3: Plot the 2D slice on test data
# We un-scale X_test to plot real numbers
X_test_real = std_scaler.inverse_transform(X_test)

plt.scatter(X_test_real[:, 0], y_test, color='blue')
# We use the Real-World coefficient for Engine Size [0,0]
plt.plot(X_test_real[:, 0], coef_original[0,0] * X_test_real[:, 0] + intercept_original, '-r')
plt.xlabel("Engine size")
plt.ylabel("Emission")
plt.title("2D Slice of the 3D Model")
plt.show()

print("\nPipeline Finished!")