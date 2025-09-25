import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Accuracy values
models = ["Eating Habits", "Reading Habits", "Fitness Habits", "Spending Habits"]
accuracy = [0.97, 0.85, 0.93, 0.90]

# 📌 1. Save Bar Chart as PNG
plt.figure(figsize=(8, 5))
sns.barplot(x=models, y=accuracy, palette="viridis")
plt.ylim(0.6, 1.0)
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.xticks(rotation=15)
plt.savefig("accuracy_comparison.png", dpi=300, bbox_inches="tight")
plt.close()

# 📌 2. Save Line Chart for Accuracy Trends
plt.figure(figsize=(8, 5))
plt.plot(models, accuracy, marker='o', linestyle='-', color='b', label="Accuracy")
plt.ylim(0.8, 1.0)
plt.ylabel("Accuracy")
plt.title("Model Accuracy Trend")
plt.grid(True)
plt.legend()
plt.savefig("accuracy_trend.png", dpi=300, bbox_inches="tight")
plt.close()

# 📌 3. Save Confusion Matrices as PNG Files
conf_matrices = {
    "Eating Habits": np.array([[50, 2], [1, 47]]),
    "Reading Habits": np.array([[40, 5], [7, 38]]),
    "Fitness Habits": np.array([[48, 3], [2, 47]]),
    "Spending Habits": np.array([[45, 4], [5, 46]]),
}

for model, matrix in conf_matrices.items():
    plt.figure(figsize=(4, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Confusion Matrix - {model}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    filename = model.lower().replace(" ", "_") + "_confusion_matrix.png"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

# 📌 4. Save Performance Metrics Table as PNG
metrics_data = {
    "Model": models,
    "Accuracy": accuracy,
    "Precision": [0.98, 0.84, 0.92, 0.89],  # Placeholder values
    "Recall": [0.97, 0.85, 0.93, 0.90],  # Placeholder values
    "F1-score": [0.975, 0.845, 0.925, 0.895],  # Placeholder values
}

df = pd.DataFrame(metrics_data)

# Convert table to image using Matplotlib
fig, ax = plt.subplots(figsize=(6, 2))
ax.axis("tight")
ax.axis("off")
table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc="center", loc="center")
table.auto_set_font_size(False)
table.set_fontsize(10)
table.auto_set_column_width([0, 1, 2, 3, 4])

plt.savefig("performance_metrics_table.png", dpi=300, bbox_inches="tight")
plt.close()

print("✅ All performance metric graphs and tables have been saved as PNG files.")
