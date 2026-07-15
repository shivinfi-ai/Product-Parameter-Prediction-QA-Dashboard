import pandas as pd
import re
import sys

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

print("Reading test.csv...")
df = pd.read_csv("test.csv")
print("Total rows:", len(df))

# Count rows containing '$'
has_dollar = df['catalog_content'].dropna().str.contains(r'\$', regex=True).sum()
print(f"Rows containing $: {has_dollar}")

# Search for the word 'price' (case-insensitive)
has_price_word = df['catalog_content'].dropna().str.contains('price', case=False).sum()
print(f"Rows containing 'price': {has_price_word}")

# Print a few examples of rows with '$'
print("\n--- Rows with $ ---")
dollar_rows = df[df['catalog_content'].fillna('').str.contains(r'\$', regex=True)].head(5)
for idx, row in dollar_rows.iterrows():
    print(f"\nRow {row['sample_id']}:")
    print(row['catalog_content'][:400])
    print("-" * 50)

# Print a few examples of rows with 'price'
print("\n--- Rows with 'price' ---")
price_rows = df[df['catalog_content'].fillna('').str.contains('price', case=False)].head(5)
for idx, row in price_rows.iterrows():
    print(f"\nRow {row['sample_id']}:")
    print(row['catalog_content'][:400])
    print("-" * 50)
