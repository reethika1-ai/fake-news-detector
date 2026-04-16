import pandas as pd

# Load datasets
true_df = pd.read_csv('True.csv')
fake_df = pd.read_csv('Fake.csv')

# Basic info
print("Real news samples:", len(true_df))
print("Fake news samples:", len(fake_df))

# Columns
print("\nReal news columns:", true_df.columns.tolist())

# Sample data
print("\nSample real headline:")
print(true_df['title'].iloc[0])

print("\nSample fake headline:")
print(fake_df['title'].iloc[0])