"""CodeAlpha Task 3: Car Price Prediction
Dataset: 'car data.csv' (CarDekho, Kaggle) - keep it in the same folder."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.compose import TransformedTargetRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. Load and inspect
df = pd.read_csv("car data.csv")
print(df.head(), "\n", df.isnull().sum(), "\n")
df = df.drop_duplicates()

# 2. Feature engineering
df["Car_Age"] = df["Year"].max() + 1 - df["Year"]
df["Log_Kms"] = np.log1p(df["Driven_kms"])      # kms driven is very skewed
df = df.drop(columns=["Year", "Car_Name", "Driven_kms"])   # Car_Name has too many unique values

# 3. EDA
plt.figure(figsize=(7, 5))
sns.heatmap(df.select_dtypes("number").corr(), annot=True, cmap="coolwarm")
plt.savefig("correlation.png", dpi=120, bbox_inches="tight"); plt.close()
sns.scatterplot(data=df, x="Present_Price", y="Selling_Price", hue="Fuel_Type")
plt.savefig("price_scatter.png", dpi=120, bbox_inches="tight"); plt.close()

# 4. Preprocessing + models
X = df.drop(columns="Selling_Price")
y = df["Selling_Price"]
cat = ["Fuel_Type", "Selling_type", "Transmission"]
num = [c for c in X.columns if c not in cat]
prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                          ("num", StandardScaler(), num)])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {"Linear Regression": LinearRegression(),
          "Ridge": Ridge(alpha=1.0),
          # tree models predict log(price) so expensive cars do not dominate the error
          "Random Forest": TransformedTargetRegressor(RandomForestRegressor(n_estimators=300, random_state=42),
                                                      func=np.log1p, inverse_func=np.expm1),
          "Gradient Boosting": TransformedTargetRegressor(GradientBoostingRegressor(random_state=42),
                                                          func=np.log1p, inverse_func=np.expm1)}
kf = KFold(5, shuffle=True, random_state=42)
rows, fitted = [], {}
for name, m in models.items():
    pipe = Pipeline([("prep", prep), ("model", m)])
    cv = cross_val_score(pipe, X, y, cv=kf, scoring="r2").mean()   # 5-fold on all data (small dataset)
    pipe.fit(X_train, y_train)
    p = pipe.predict(X_test)
    rows.append((name, cv, r2_score(y_test, p), mean_absolute_error(y_test, p),
                 np.sqrt(mean_squared_error(y_test, p))))
    fitted[name] = pipe
res = pd.DataFrame(rows, columns=["Model", "CV R2 (5-fold)", "Test R2", "MAE", "RMSE"])
print(res.round(3).to_string(index=False))

# 5. Best model: actual vs predicted
best = res.sort_values("CV R2 (5-fold)", ascending=False).iloc[0]["Model"]
pred = fitted[best].predict(X_test)
plt.scatter(y_test, pred); plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")
plt.xlabel("Actual price (lakhs)"); plt.ylabel("Predicted price"); plt.title(f"Actual vs Predicted - {best}")
plt.savefig("actual_vs_predicted.png", dpi=120, bbox_inches="tight")
print("Best model:", best)
