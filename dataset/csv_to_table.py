import csv
import matplotlib.pyplot as plt
import pandas as pd

filename = "reading.csv"

def analyze_csv(filename):
    """
    Reads a CSV file and returns structured metadata.
    
    Args:
        filename: Path to the CSV file.

    Returns:
        A list of lists representing a table with headers:
        - 'Attribute'
        - 'Value'
    """
    with open(filename, 'r') as csvfile:
        reader = csv.reader(csvfile)
        header = next(reader)  # Get the header row
        num_columns = len(header)
        num_rows = sum(1 for _ in reader)  # Count rows excluding header

        # Reopen file to read the first row as a sample
        with open(filename, 'r') as csvfile:
            reader = csv.reader(csvfile)
            sample_row = next(reader)

        # Limit the sample row to avoid overflowing text
        sample_text = ", ".join(sample_row[:5]) + "..." if len(sample_row) > 5 else ", ".join(sample_row)

        return [
            ["File Name", filename],
            ["Number of Rows", num_rows],
            ["Number of Columns", num_columns],
            ["Sample Row", sample_text]
        ]

# Fetch table data
table_data = analyze_csv(filename)

# Convert to DataFrame
df = pd.DataFrame(table_data, columns=["Attribute", "Value"])

# Plot Table
fig, ax = plt.subplots(figsize=(7, 2))
ax.axis('tight')
ax.axis('off')
table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc='center', loc='center')

# Adjust font size and enable text wrapping
table.auto_set_font_size(False)
table.set_fontsize(10)
table.auto_set_column_width([0, 1])  # Adjust column width

# Display
plt.show()


plt.savefig("reading_table.png", bbox_inches='tight', dpi=300)
