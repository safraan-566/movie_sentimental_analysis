
import pandas as pd

# Step 1: Load dataset
df = pd.read_excel("data/IMDB.xlsx")

# Step 2: Display first 5 rows
print("FIRST 5 RECORDS:")
print(df.head())

# Step 3: Display last 5 rows
print("\nLAST 5 RECORDS:")
print(df.tail())

# Step 4: Check dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# Step 5: Check column names
print("\nCOLUMN NAMES:")
print(df.columns)

# Step 6: Check data types
print("\nDATA TYPES:")
print(df.dtypes)

# Step 7: Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Step 8: Check duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

# Step 9: Check sentiment distribution
print("\nSENTIMENT DISTRIBUTION:")
print(df["sentiment"].value_counts())

# Step 10: Dataset information
print("\nDATASET INFORMATION:")
print(df.info())
