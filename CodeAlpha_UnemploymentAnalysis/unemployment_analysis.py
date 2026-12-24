"""CodeAlpha Task 2: Unemployment Analysis with Python
Files (same folder): 'Unemployment in India.csv' (May 2019 - Jun 2020, Rural/Urban)
                     'Unemployment_Rate_upto_11_2020.csv' (Jan - Oct 2020, with zones)"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

RENAME = {"Estimated Unemployment Rate (%)": "Unemployment",
          "Estimated Employed": "Employed",
          "Estimated Labour Participation Rate (%)": "LabourParticipation"}

def load(path):
    d = pd.read_csv(path, encoding="utf-8-sig")
    d.columns = d.columns.str.strip()
    d = d.rename(columns=RENAME).dropna(how="all")   # file 1 has empty rows
    d = d.dropna(subset=["Region", "Date"]).drop_duplicates()
    d["Date"] = pd.to_datetime(d["Date"].str.strip(), format="%d-%m-%Y")
    return d

df = load("Unemployment in India.csv")
df2 = load("Unemployment_Rate_upto_11_2020.csv").rename(columns={"Region.1": "Zone"})
print(df.shape, df2.shape)
print(df.describe().round(2), "\nMissing:\n", df.isnull().sum(), "\n")

LOCKDOWN = pd.Timestamp("2020-03-25")
df["Period"] = np.where(df["Date"] >= pd.Timestamp("2020-03-01"), "Covid period", "Before Covid")

# 1. National trend (file 1) + lockdown marker
monthly = df.groupby("Date")["Unemployment"].mean()
plt.figure(figsize=(11, 5)); monthly.plot(marker="o")
plt.axvline(LOCKDOWN, color="red", ls="--", label="Lockdown (25 Mar 2020)")
plt.title("Average unemployment rate in India"); plt.ylabel("%"); plt.legend()
plt.savefig("national_trend.png", dpi=120, bbox_inches="tight"); plt.close()
print("Monthly average unemployment (%):\n", monthly.round(2), "\n")

# 2. Covid impact
print(df.groupby("Period")["Unemployment"].agg(["mean", "median", "max"]).round(2), "\n")
plt.figure(figsize=(7, 5)); sns.boxplot(data=df, x="Period", y="Unemployment")
plt.title("Unemployment before vs during Covid")
plt.savefig("covid_boxplot.png", dpi=120, bbox_inches="tight"); plt.close()

# 3. Rural vs urban
ru = df.groupby(["Date", "Area"])["Unemployment"].mean().unstack()
ru.plot(figsize=(11, 5), marker="o", title="Rural vs Urban unemployment")
plt.axvline(LOCKDOWN, color="red", ls="--")
plt.savefig("rural_urban.png", dpi=120, bbox_inches="tight"); plt.close()
print("Rural vs Urban average:\n", df.groupby(["Area", "Period"])["Unemployment"].mean().round(2).unstack(), "\n")

# 4. State-wise impact
pre = df[df["Period"] == "Before Covid"].groupby("Region")["Unemployment"].mean()
post = df[df["Period"] == "Covid period"].groupby("Region")["Unemployment"].mean()
impact = (post - pre).dropna().sort_values(ascending=False)
print("Biggest rise (percentage points):\n", impact.head(5).round(2), "\n")
impact.plot(kind="barh", figsize=(8, 9), title="Rise in avg unemployment after Covid (pp)")
plt.gca().invert_yaxis()
plt.savefig("statewise_impact.png", dpi=120, bbox_inches="tight"); plt.close()

# 5. Seasonal pattern (pre-Covid months only: May-Feb 2019/20)
season = df[df["Period"] == "Before Covid"].groupby(df["Date"].dt.month_name())["Unemployment"].mean()
season.plot(kind="bar", figsize=(9, 4), title="Average unemployment by month (before Covid)")
plt.savefig("seasonality.png", dpi=120, bbox_inches="tight"); plt.close()

# 6. Zone view up to Oct 2020 (file 2)
zone = df2.pivot_table(index="Zone", columns="Date", values="Unemployment", aggfunc="mean")
zone.columns = zone.columns.strftime("%b")
plt.figure(figsize=(11, 3.5)); sns.heatmap(zone, annot=True, fmt=".1f", cmap="YlOrRd")
plt.title("Unemployment (%) by zone, 2020")
plt.savefig("zone_heatmap.png", dpi=120, bbox_inches="tight"); plt.close()
print("National average by month, 2020 (file 2):\n", df2.groupby("Date")["Unemployment"].mean().round(2), "\n")
print("Correlation:\n", df[["Unemployment", "Employed", "LabourParticipation"]].corr().round(2))
