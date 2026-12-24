"""CodeAlpha Task 4: Sales Prediction using Python
Dataset: 'Advertising.csv' (TV, Radio, Newspaper, Sales) - keep it in the same folder."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. Load and clean
df = pd.read_csv("Advertising.csv", index_col=0)
df = df.loc[:, ~df.columns.str.contains("^Unnamed")].drop_duplicates()
print(df.describe(), "\nMissing:", df.isnull().sum().sum(), "\n")

# 2. EDA
sns.pairplot(df, x_vars=["TV", "Radio", "Newspaper"], y_vars="Sales", kind="reg", height=4)
plt.savefig("sales_vs_channels.png", dpi=120, bbox_inches="tight"); plt.close()
plt.figure(figsize=(5, 4)); sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.savefig("correlation.png", dpi=120, bbox_inches="tight"); plt.close()

# 3. Models
X, y = df[["TV", "Radio", "Newspaper"]], df["Sales"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
models = {"Linear Regression": LinearRegression(),
          "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42)}
rows = []
for name, m in models.items():
    cv = cross_val_score(m, X_train, y_train, cv=5, scoring="r2").mean()
    m.fit(X_train, y_train); p = m.predict(X_test)
    rows.append((name, cv, r2_score(y_test, p), mean_absolute_error(y_test, p),
                 np.sqrt(mean_squared_error(y_test, p))))
print(pd.DataFrame(rows, columns=["Model", "CV R2", "Test R2", "MAE", "RMSE"]).round(3).to_string(index=False))

# 4. Impact of advertising: coefficients of the linear model
lr = models["Linear Regression"]
coef = pd.Series(lr.coef_, index=X.columns)
print("\nExtra sales (units) for +1 unit ad spend, other channels fixed:\n", coef.round(4))
rf_imp = pd.Series(models["Random Forest"].feature_importances_, index=X.columns)
print("\nRandom Forest feature importance:\n", rf_imp.round(3))

# 5. What-if scenario
what_if = pd.DataFrame([[200, 40, 20]], columns=X.columns)
print("\nPredicted sales for TV=200, Radio=40, Newspaper=20:", round(lr.predict(what_if)[0], 2))
coef.plot(kind="bar", title="Effect of each channel on sales")
plt.savefig("channel_effect.png", dpi=120, bbox_inches="tight")
