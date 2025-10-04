import pandas as pd
from pandas import json_normalize  
import zipfile
import json
import matplotlib.pyplot as plt
import seaborn as sns
print("🚀 Starting Data Cleaning Project...")
with zipfile.ZipFile("AB_NYC_2019.csv.zip", 'r') as z:
    with z.open("AB_NYC_2019.csv") as f:
        airbnb_df = pd.read_csv(f)
with open("CA_category_id.json", "r") as f:
    categories_json = json.load(f)
categories_df = json_normalize(categories_json['items'])
print("✅ Data loaded successfully")
print("\n--- Airbnb Dataset Info ---")
print(airbnb_df.info())
print("\nMissing values:\n", airbnb_df.isnull().sum())
print("\nDuplicates:", airbnb_df.duplicated().sum())
print("\n--- Categories Dataset Sample ---")
print(categories_df.head())
airbnb_df = airbnb_df.dropna(thresh=10)
airbnb_df['reviews_per_month'] = airbnb_df['reviews_per_month'].fillna(0)
airbnb_df['last_review'] = pd.to_datetime(airbnb_df['last_review'], errors='coerce')
print("\n✅ Missing values handled")
airbnb_df = airbnb_df.drop_duplicates()
print("\n✅ Duplicates removed")
airbnb_df['name'] = airbnb_df['name'].astype(str).str.strip().str.lower()
airbnb_df['host_name'] = airbnb_df['host_name'].astype(str).str.strip().str.lower()
print("\n✅ Standardization done")
before = airbnb_df.shape[0]
airbnb_df = airbnb_df[airbnb_df['price'] <= 1000]
after = airbnb_df.shape[0]
print(f"\n✅ Outliers removed (Price > 1000). Rows dropped: {before - after}")
plt.figure(figsize=(8,4))
sns.boxplot(x=airbnb_df['price'])
plt.title("Price Distribution after Outlier Removal")
plt.show(block=True) 
categories_df = categories_df[['id', 'snippet.title']]
categories_df = categories_df.rename(columns={'snippet.title': 'category_name'})
categories_df['id'] = categories_df['id'].astype(int)
print("\n✅ YouTube Categories cleaned")
airbnb_df.to_csv("cleaned_airbnb.csv", index=False)
categories_df.to_csv("cleaned_youtube_categories.csv", index=False)
print("\n🎉 Data Cleaning Complete! Cleaned files saved as:")
print(" - cleaned_airbnb.csv")
print(" - cleaned_youtube_categories.csv")
input("\nPress Enter to exit...")