
import pandas as pd
import os

# Load dataset
file_path = "data/raw/Metro_Interstate_Traffic_Volume.csv/Metro_Interstate_Traffic_Volume.csv"

df = pd.read_csv(file_path)

print("Original Dataset Shape:", df.shape)

# Handle missing values
df['holiday'] = df['holiday'].fillna('None')

# Convert date_time into datetime format
df['date_time'] = pd.to_datetime(df['date_time'])

# Extract useful time features
df['hour'] = df['date_time'].dt.hour
df['day'] = df['date_time'].dt.day
df['month'] = df['date_time'].dt.month
df['day_of_week'] = df['date_time'].dt.dayofweek

# Weekend feature
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

# Remove unnecessary column
df = df.drop(columns=['weather_description'])

# Save processed dataset
os.makedirs("data/processed", exist_ok=True)

df.to_csv("data/processed/traffic_cleaned.csv", index=False)

print("Preprocessing completed!")
print("Cleaned Dataset Shape:", df.shape)
print("Remaining Missing Values:")
print(df.isnull().sum())

