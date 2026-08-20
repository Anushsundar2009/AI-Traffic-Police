import pandas as pd

csv_path = r"C:\Users\Anush\Downloads\VehiclesDataset\train\_classes.csv"

df = pd.read_csv(csv_path)

print("Columns:")
print(df.columns.tolist())

print("\nNumber of images:")
print(len(df))

print("\nFirst 5 rows:")
print(df.head())

print("\nClass totals:")
print(df[["Bus", "Motorcycle", "car", "truck"]].sum())