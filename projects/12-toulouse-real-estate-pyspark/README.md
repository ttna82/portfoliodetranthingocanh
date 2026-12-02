# 🏘️ Toulouse Real Estate with PySpark

*Group project · Big Data Tools for Business (with Charlotte Perdaems and Clara Bensaid)*

**Business problem.** How have property prices moved in Toulouse and its suburbs over five years, and what drives them?

**Approach.** Five years of sale transactions loaded into Spark. Cleaning and casting, price per m², outlier removal, then five questions: price per m² over time, houses vs apartments, most and least expensive towns, Toulouse vs suburbs, and IQR outlier detection by town and property type. A bonus Spark MLlib pipeline compares Linear Regression and Random Forest for predicting price.

**Tools.** PySpark, Spark SQL functions, Spark MLlib, pandas, matplotlib, seaborn

## Code

[`code/toulouse_real_estate.py`](code/toulouse_real_estate.py)

**How to run**

```bash
pip install pyspark seaborn matplotlib pandas
python code/toulouse_real_estate.py
```

Set `DATA_PATH` at the top of section 2 to the transactions CSV (columns: sale_date, city, postal_code, type_residence, type_sale, land_area, living_area, n_rooms, price). On Colab the script mounts Google Drive first.

[← Back to the portfolio deck](https://ttna82.github.io/portfoliodetranthingocanh/)
