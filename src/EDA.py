import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load real retail dataset
df = pd.read_csv(
    "data/Online_Retail.csv",
    encoding="latin1"
)

# Display first 5 records
print(df.head())

# Dataset information
print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check unique customers
print("\nUnique Customers:")
print(df["CustomerID"].nunique())

# Check unique products
print("\nUnique Products:")
print(df["StockCode"].nunique())

# Check countries
print("\nUnique Countries:")
print(df["Country"].nunique())

# Check quantity and price
print("\nQuantity Statistics:")
print(df["Quantity"].describe())

print("\nPrice Statistics:")
print(df["UnitPrice"].describe())

# Create a copy
df_clean = df.copy()

# Remove records with missing customer or product IDs
df_clean = df_clean.dropna(
    subset=["CustomerID", "StockCode"]
)

# Remove cancelled transactions
df_clean = df_clean[
    ~df_clean["InvoiceNo"].astype(str).str.startswith("C")
]

# Remove invalid quantities
df_clean = df_clean[
    df_clean["Quantity"] > 0
]

# Remove invalid prices
df_clean = df_clean[
    df_clean["UnitPrice"] > 0
]

# Remove exact duplicate rows
df_clean = df_clean.drop_duplicates()

# Reset index
df_clean = df_clean.reset_index(drop=True)

print("Original Dataset:", df.shape)

print("Cleaned Dataset:", df_clean.shape)

print("\nRemaining Missing Values:")
print(df_clean.isnull().sum())

df_clean.to_csv(
    "data/cleaned_online_retail.csv",
    index=False
)

print("Cleaned dataset saved successfully!")