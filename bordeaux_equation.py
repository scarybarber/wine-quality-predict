## Predicting Wine Quality with Linear Regression — "Bordeaux Equation"


## Setup: import libraries
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn import metrics

# If you're in Jupyter, uncomment this:
# %matplotlib inline

sns.set()

# import the dataset
data_url = "https://users.ox.ac.uk/~mast7218/ml4business/wine.csv"
data = pd.read_csv(data_url)



## data exploration 

# peek at the first 6 and last 5 rows
print(data.head(6))
print(data.tail(5))

# ---- numerical exploration
# how many rows/columns?
n_rows, n_cols = data.shape
print(f"\nThis dataset has {n_rows} rows and {n_cols} columns.")

# descriptive statistics 
print(data.describe().T)

# info & dtypes
print(data.dtypes.to_frame("dtype"))


# ---- graphical exploration 
# correlation matrix
corr = data.corr(numeric_only = True)
print(corr)

# heatmap of correlations (20x20 inches)
plt.figure(figsize = (20,20))
sns.heatmap(corr, annot = True, fmt = ".2f", square = True, cbar = True)
plt.title("Correlation Heatmap")
plt.tight_layout
plt.show()

# price distribution (histogram)
plt.figure()
sns.histplot(data["Price"], bins = 10, kde = True)
plt.xlabel("Price")
plt.ylabel("Count")
plt.title("Distribution of Wine Prices")
plt.tight_layout()
plt.show()

# scatter: harvestrain vs price
plt.figure()
sns.scatterplot(data=data, x= "HarvestRain", y= "Price")
plt.title("Harvest Rain vs Price")
plt.tight_layout()
plt.show()


## Outliers

# Which year had 376 mm WinterRain?
yr_376 = data.loc[data["WinterRain"] == 376, "Year"].tolist()
print(f"\nYear(s) with WinterRain = 376 mm: {yr_376 if yr_376 else 'None found'}")

# Which year had 830 mm WinterRain?
yr_830 = data.loc[data["WinterRain"] == 830, "Year"].tolist()
print(f"Year(s) with WinterRain = 830 mm: {yr_830 if yr_830 else 'None found'}")

# Sort by WinterRain ascending
sorted_by_winter = data.sort_values(by="WinterRain", ascending=True).reset_index(drop=True)
print("\nData sorted by WinterRain (ascending, first 10 rows):")
print(sorted_by_winter.head(10))

# Inspect AGST vs Price
plt.figure()
sns.scatterplot(data=data, x="AGST", y="Price")
plt.title("AGST vs Price")
plt.tight_layout()
plt.show()

# Find cases where AGST is higher than average but Price is lower than average
agst_mean = data["AGST"].mean()
price_mean = data["Price"].mean()
print(f"\nThe mean for AGST is {agst_mean:.6f}")
print(f"The mean for Price is {price_mean:.6f}")

outliers = data[(data["AGST"] >= agst_mean) & (data["Price"] <= price_mean)]
print("\nRows where AGST >= mean(AGST) and Price <= mean(Price):")
print(outliers)



## train a linear regression model
# seperate target and predictors; drop 'year' not actionable
x_train = data.drop(["Price", "Year"], axis= 1)
y_train = data["Price"]

# make a linear regressor
lm = LinearRegression()

# train the regressor
lm.fit(x_train, y_train)

# intercept and coefficients
print("\nModel intercept:")
print(lm.intercept_)

print("\nModel coefficients (aligned with feature names):")
print(pd.DataFrame(
    {"feature": x_train.columns, "coefficient": lm.coef_})
)



## make predictions - training set
y_pred = lm.predict(x_train)

r_squared = metrics.r2_score(y_train,y_pred)
print(f"\nTraining R^2: {r_squared:.6f}")

MAE = metrics.mean_absolute_error(y_train,y_pred)
MSE = metrics.mean_squared_error(y_train,y_pred)
RMSE = np.sqrt(MSE)
print(f"Training MAE: {MAE:.6f}")
print(f"Training MSE: {MSE:.6f}")
print(f"Training RMSE: {RMSE:.6f}")

# visual inspection: actual vs predicted 
plt.figure()
sns.scatterplot(x= y_train, y= y_pred)
# y = x reference line
y_min, y_max = min(y_train.min(), y_pred.min()), max(y_train.max(), y_pred.max())
plt.plot([y_min, y_max], [y_min, y_max], linestyle="--")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Training Set: Actual vs Predicted")
plt.tight_layout()
plt.show()




## Predictions — Testing set
test_url = "https://users.ox.ac.uk/~mast7218/ml4business/wineTest.csv"
data_test = pd.read_csv(test_url)

print("\nTest data (head):")
print(data_test.head())

X_test = data_test.drop(["Price", "Year"], axis=1)
y_test = data_test["Price"]

y_test_pred = lm.predict(X_test)

# Metrics on test set
r2_test = metrics.r2_score(y_test, y_test_pred)
mae_test = metrics.mean_absolute_error(y_test, y_test_pred)
mse_test = metrics.mean_squared_error(y_test, y_test_pred)
rmse_test = np.sqrt(mse_test)

# Adjusted R^2
n_test = len(y_test)
p = X_test.shape[1]
if n_test - p - 1 != 0:
    r2_adj_test = 1 - (1 - r2_test) * (n_test - 1) / (n_test - p - 1)
else:
    r2_adj_test = np.nan

print("\n=== Test Set Performance ===")
print(f"R^2: {r2_test:.12f}")
print(f"Adjusted R^2: {r2_adj_test:.12f}")
print(f"MAE: {mae_test:.12f}")
print(f"MSE: {mse_test:.12f}")
print(f"RMSE: {rmse_test:.12f}")

# Visual inspection: Actual vs Predicted (test)
plt.figure()
sns.scatterplot(x=y_test, y=y_test_pred)
# y = x reference line
y_min_t, y_max_t = min(y_test.min(), y_test_pred.min()), max(y_test.max(), y_test_pred.max())
plt.plot([y_min_t, y_max_t], [y_min_t, y_max_t], linestyle="--")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Test Set: Actual vs Predicted")
plt.tight_layout()
plt.show()



## Short textual interpretations (printed)
print("\nINTERPRETATION NOTES")
print("- Intercept: expected price when all predictors are zero (not always meaningful in isolation).")
print("- Coefficients: change in predicted price for a one-unit increase in the feature, holding others constant.")
print("- R^2 on train shows how much variance is explained in-sample; too high vs test can hint at overfit.")
print("- Test metrics reflect generalization on unseen vintages; compare Train vs Test to gauge stability.")

