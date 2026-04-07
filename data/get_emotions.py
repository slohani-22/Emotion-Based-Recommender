import pandas as pd

df = pd.read_csv("cleaned_goemotions.csv")
print(sorted(df["emotion"].unique()))

