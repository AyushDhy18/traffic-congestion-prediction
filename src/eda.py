
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("data/processed/traffic_cleaned.csv")

# Create reports folder
os.makedirs("reports/graphs", exist_ok=True)

# 1. Traffic distribution
plt.figure(figsize=(10, 5))
sns.histplot(df['traffic_volume'], bins=50, kde=True)
plt.title("Traffic Volume Distribution")
plt.xlabel("Traffic Volume")
plt.savefig("reports/graphs/traffic_distribution.png")
plt.show()

# 2. Average traffic by hour
hourly_traffic = df.groupby('hour')['traffic_volume'].mean()

plt.figure(figsize=(10, 5))
hourly_traffic.plot(kind='line', marker='o')
plt.title("Average Traffic by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Traffic Volume")
plt.grid()
plt.savefig("reports/graphs/hourly_traffic.png")
plt.show()

# 3. Traffic by day of week
plt.figure(figsize=(10, 5))
sns.barplot(data=df, x='day_of_week', y='traffic_volume')
plt.title("Traffic by Day of Week")
plt.savefig("reports/graphs/weekly_traffic.png")
plt.show()

print("EDA completed successfully!")
