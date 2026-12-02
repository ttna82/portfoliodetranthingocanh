"""Toulouse Real Estate: data exploration with PySpark

Author: TRAN Thi Ngoc Anh
Course: Big Data Tools for Business (group project with Charlotte PERDAEMS and Clara BENSAID)
Originally written as a Google Colab notebook.
"""

"""
# Part 2: Real Estate Market Data Exploration – Toulouse & Suburbs
### Big Data Tools for Business – Group Project
**Group Members:** Charlotte PERDAEMS, Clara BENSAID, TRAN Thi Ngoc Anh

Using **PySpark** to explore 5 years of real estate transactions in the Toulouse area.
Dataset columns: sale_date, city, postal_code, type_residence, type_sale, land_area, living_area, n_rooms, price

## 0. Environment Setup (Google Colab)
"""

# In Colab run:  !pip install pyspark==4.0.0 seaborn matplotlib -q

try:  # only on Google Colab
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass  # running locally: set the data paths below

"""## 1. Initialize Spark"""

import pyspark
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


spark = SparkSession.builder \
    .appName("ToulouseRealEstate") \
    .getOrCreate()

print("Spark version:", spark.version)

"""## 2. Load Data
Update  to point to your real estate CSV file on Google Drive.
"""

# ---- UPDATE THIS PATH ----
DATA_PATH = "data/project_data_real_estate_toulouse_and_suburbs.csv"
# On Colab with Google Drive, use instead:
# DATA_PATH = "/content/drive/MyDrive/pySpark group project/project_data_real_estate_toulouse_and_suburbs.csv"
# Column separator – update if needed (;  or  ,)
SEP = ";"
# --------------------------

df = spark.read.csv(DATA_PATH, header=True, inferSchema=True, sep=SEP)

print("Rows:", df.count(), " | Columns:", len(df.columns))
df.printSchema()
df.show(5)

"""## 3. Data Cleaning & Feature Engineering"""

import pyspark
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


# Rename columns to standardised names if needed – adjust to match actual CSV headers
RENAME = {
    "SaleDate": "sale_date",
    "SaleType": "type_sale",
    "Price": "price",
    "PostCode": "postal_code",
    "City": "city",
    "NbRooms": "n_rooms",
    "ResidenceType": "type_residence",
    "LivingArea": "living_area",
    "LandArea": "land_area"
}
for old, new in RENAME.items():
    if old in df.columns:
        df = df.withColumnRenamed(old, new)

# Cast key numeric columns
for col_name in ["price", "living_area", "land_area", "n_rooms"]:
    if col_name in df.columns:
        # Always attempt to replace commas with periods and cast to double
        # This handles cases where inferSchema might have incorrectly identified a column type
        # Using cast('double') instead of try_cast
        df = df.withColumn(col_name, F.regexp_replace(F.col(col_name).cast("string"), ",", ".").cast("double"))

# Parse date, extract year and quarter
if "sale_date" in df.columns:
    df = df.withColumn("sale_date", F.to_date(F.col("sale_date"), "dd/MM/yyyy")) # Specify date format
    df = df.withColumn("year",    F.year("sale_date"))
    df = df.withColumn("quarter", F.quarter("sale_date"))

# Price per sqm
df = df.withColumn(
    "price_per_sqm",
    F.when(
        (F.col("living_area").isNotNull()) & (F.col("living_area") > 0),
        F.round(F.col("price") / F.col("living_area"), 2)
    ).otherwise(None)
)

# Remove obvious outliers (price <= 0 or impossibly high)
df_clean = df.filter(
    (F.col("price") > 0) & (F.col("price") < 5_000_000) &
    (F.col("living_area") > 5) & (F.col("living_area") < 1000)
)

print("Clean rows:", df_clean.count())
df_clean.describe(["price", "living_area", "price_per_sqm", "n_rooms"]).show()

"""## 4. Key Finding 1 — Price per m² Evolution Over Time"""

price_trend = df_clean.groupBy("year").agg(
    F.round(F.avg("price_per_sqm"), 0).alias("avg_price_sqm"),
    F.round(F.avg("price"), 0).alias("avg_price"),
    F.count("*").alias("n_transactions")
).orderBy("year").toPandas()

fig, ax1 = plt.subplots(figsize=(10, 5))
ax2 = ax1.twinx()
ax1.plot(price_trend["year"], price_trend["avg_price_sqm"], "b-o", label="Avg €/m²")
ax2.bar(price_trend["year"], price_trend["n_transactions"], alpha=0.25, color="grey", label="Transactions")
ax1.set_xlabel("Year"); ax1.set_ylabel("Avg Price per m² (€)", color="blue")
ax2.set_ylabel("Number of Transactions", color="grey")
ax1.set_title("Real Estate Price per m² Evolution – Toulouse Area", fontsize=13)
ax1.legend(loc="upper left"); ax2.legend(loc="upper right")
plt.tight_layout(); plt.show()

print(price_trend.to_string(index=False))

"""## 5. Key Finding 2 — House vs Apartment Price Comparison"""

# Assumes type_residence column contains values like "Maison"/"Appartement"
res_type_col = "type_residence"  # update if column has a different name

if res_type_col in df_clean.columns:
    type_stats = df_clean.groupBy(res_type_col, "year").agg(
        F.round(F.avg("price_per_sqm"), 0).alias("avg_price_sqm")
    ).orderBy(res_type_col, "year").toPandas()

    fig, ax = plt.subplots(figsize=(10, 5))
    for rtype, grp in type_stats.groupby(res_type_col):
        ax.plot(grp["year"], grp["avg_price_sqm"], marker="o", label=rtype)
    ax.set_title("Avg Price/m² by Residence Type Over Time", fontsize=13)
    ax.set_xlabel("Year"); ax.set_ylabel("Avg €/m²")
    ax.legend(); plt.tight_layout(); plt.show()

    # Box plot for latest year
    latest = df_clean.filter(F.col("year") == df_clean.agg(F.max("year")).collect()[0][0])
    latest_pd = latest.select(res_type_col, "price_per_sqm").dropna().toPandas()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=latest_pd, x=res_type_col, y="price_per_sqm", palette="Set2", ax=ax)
    ax.set_title("Price/m² Distribution: Houses vs Apartments (Latest Year)", fontsize=12)
    ax.set_ylabel("€/m²"); plt.tight_layout(); plt.show()

"""## 6. Key Finding 3 — Top & Bottom Cities by Average Price/m²"""

city_col = "city"  # update if column has a different name

if city_col in df_clean.columns:
    city_stats = df_clean.groupBy(city_col).agg(
        F.round(F.avg("price_per_sqm"), 0).alias("avg_price_sqm"),
        F.count("*").alias("n_sales")
    ).filter(F.col("n_sales") >= 20)  # min 20 transactions for reliability

    top10 = city_stats.orderBy(F.desc("avg_price_sqm")).limit(10).toPandas()
    bot10 = city_stats.orderBy("avg_price_sqm").limit(10).toPandas()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(top10[city_col][::-1], top10["avg_price_sqm"][::-1], color="steelblue")
    axes[0].set_title("Top 10 Most Expensive Cities (€/m²)")
    axes[1].barh(bot10[city_col][::-1], bot10["avg_price_sqm"][::-1], color="seagreen")
    axes[1].set_title("Top 10 Most Affordable Cities (€/m²)")
    for ax in axes: ax.set_xlabel("Avg €/m²")
    plt.suptitle("City-level Price Comparison – Toulouse Area", fontsize=13)
    plt.tight_layout(); plt.show()

"""## 7. Key Finding 4 — Toulouse vs Suburbs"""

toulouse_kw = "toulouse"  # lowercase match

if city_col in df_clean.columns:
    df_tagged = df_clean.withColumn(
        "zone",
        F.when(F.lower(F.col(city_col)).contains(toulouse_kw), "Toulouse")
         .otherwise("Suburbs")
    )

    zone_year = df_tagged.groupBy("zone", "year").agg(
        F.round(F.avg("price_per_sqm"), 0).alias("avg_price_sqm"),
        F.round(F.avg("price"), 0).alias("avg_price")
    ).orderBy("zone", "year").toPandas()

    fig, ax = plt.subplots(figsize=(10, 5))
    for zone, grp in zone_year.groupby("zone"):
        ax.plot(grp["year"], grp["avg_price_sqm"], marker="o", label=zone)
    ax.set_title("Toulouse vs Suburbs – Avg Price per m² Over Time", fontsize=13)
    ax.set_xlabel("Year"); ax.set_ylabel("Avg €/m²")
    ax.legend(); plt.tight_layout(); plt.show()

    summary = df_tagged.groupBy("zone").agg(
        F.round(F.avg("price_per_sqm"), 0).alias("avg_sqm"),
        F.round(F.avg("living_area"), 1).alias("avg_area_m2"),
        F.round(F.avg("n_rooms"), 1).alias("avg_rooms"),
        F.count("*").alias("n_transactions")
    )
    summary.show()

"""## 8. Key Finding 5 — Outlier Detection in Sales Prices"""

from pyspark.sql.window import Window

# IQR method per city & residence type
window_spec = Window.partitionBy(city_col, res_type_col)

df_iqr = df_clean.withColumn("q1", F.expr("percentile_approx(price_per_sqm, 0.25)").over(window_spec)) \
                 .withColumn("q3", F.expr("percentile_approx(price_per_sqm, 0.75)").over(window_spec)) \
                 .withColumn("iqr", F.col("q3") - F.col("q1")) \
                 .withColumn("is_outlier",
                     (F.col("price_per_sqm") < F.col("q1") - 1.5 * F.col("iqr")) |
                     (F.col("price_per_sqm") > F.col("q3") + 1.5 * F.col("iqr"))
                 )

n_outliers = df_iqr.filter("is_outlier").count()
n_total    = df_iqr.count()
print(f"Outliers: {n_outliers} / {n_total} ({100*n_outliers/n_total:.1f}%)")

# Scatter: price vs living_area colored by outlier flag
sample = df_iqr.select("living_area", "price", "is_outlier") \
               .dropna().sample(fraction=0.1, seed=42).toPandas()

fig, ax = plt.subplots(figsize=(9, 5))
normal   = sample[~sample["is_outlier"]]
outliers = sample[sample["is_outlier"]]
ax.scatter(normal["living_area"],   normal["price"],   s=5,  alpha=0.4, label="Normal",  color="steelblue")
ax.scatter(outliers["living_area"], outliers["price"], s=15, alpha=0.8, label="Outlier", color="red")
ax.set_xlabel("Living Area (m²)"); ax.set_ylabel("Price (€)")
ax.set_title("Price vs Living Area — Outlier Detection", fontsize=13)
ax.legend(); plt.tight_layout(); plt.show()

"""## 9. Bonus — Price Prediction with Spark MLlib
Linear Regression model to predict property price from living area, number of rooms, and zone (Toulouse vs suburbs).
"""

from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator

# Prepare ML dataset
ml_df = df_tagged.select("living_area", "n_rooms", "zone", res_type_col, "price") \
                 .dropna()

# Encode categoricals
zone_idx  = StringIndexer(inputCol="zone",          outputCol="zone_idx")
type_idx  = StringIndexer(inputCol=res_type_col,     outputCol="type_idx")
zone_ohe  = OneHotEncoder(inputCols=["zone_idx"],    outputCols=["zone_ohe"])
type_ohe  = OneHotEncoder(inputCols=["type_idx"],    outputCols=["type_ohe"])

assembler = VectorAssembler(
    inputCols=["living_area", "n_rooms", "zone_ohe", "type_ohe"],
    outputCol="features"
)

lr  = LinearRegression(featuresCol="features", labelCol="price")
rf  = RandomForestRegressor(featuresCol="features", labelCol="price", numTrees=50)

train, test = ml_df.randomSplit([0.8, 0.2], seed=42)

for model, name in [(lr, "Linear Regression"), (rf, "Random Forest")]:
    pipeline = Pipeline(stages=[zone_idx, type_idx, zone_ohe, type_ohe, assembler, model])
    fitted   = pipeline.fit(train)
    preds    = fitted.transform(test)
    evaluator = RegressionEvaluator(labelCol="price", predictionCol="prediction")
    rmse = evaluator.setMetricName("rmse").evaluate(preds)
    r2   = evaluator.setMetricName("r2").evaluate(preds)
    print(f"{name}: RMSE={rmse:,.0f} €   R²={r2:.3f}")

"""## 10. Summary of Key Findings
Each section above prints its own figures and tables when the script runs on the
full dataset; see the project README for what each finding looks at.
"""
