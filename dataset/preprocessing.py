import pandas as pd

# Load the dataset
file_path = "fitness.csv"  # Change this if the file is in another location
df = pd.read_csv(file_path)

# Remove leading/trailing spaces in column names
df.columns = df.columns.str.strip()

# Convert 'Max_BPM' to numeric by removing non-numeric characters
df["Max_BPM"] = df["Max_BPM"].astype(str).str.replace(r'\D', '', regex=True)
df["Max_BPM"] = pd.to_numeric(df["Max_BPM"], errors='coerce')

# Identify numerical and categorical columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

# Fill missing values
## Numerical columns with median
df[num_cols] = df[num_cols].apply(lambda x: x.fillna(x.median()))

## Categorical columns with mode
df[cat_cols] = df[cat_cols].apply(lambda x: x.fillna(x.mode()[0]))

# Convert categorical columns to category type
df[cat_cols] = df[cat_cols].astype('category')

# Save the cleaned dataset
df.to_csv("fitness_cleaned.csv", index=False)

print("Data preprocessing completed. Cleaned file saved as 'fitness_cleaned.csv'")
