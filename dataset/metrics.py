import main
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def generate_performance_graphs():
    # Example performance metrics (replace with actual results from main.py)
    metrics = {
        'Accuracy': [0.85, 0.88, 0.90, 0.87, 0.89],
        'Precision': [0.83, 0.86, 0.89, 0.85, 0.87],
        'Recall': [0.80, 0.84, 0.88, 0.83, 0.86],
        'F1-score': [0.82, 0.85, 0.88, 0.84, 0.86]
    }
    
    df = pd.DataFrame(metrics, index=['Fold 1', 'Fold 2', 'Fold 3', 'Fold 4', 'Fold 5'])
    
    # Plot performance metrics
    plt.figure(figsize=(10, 6))
    df.plot(kind='bar', colormap='viridis', alpha=0.8)
    plt.title('Model Performance Metrics Across Folds')
    plt.ylabel('Score')
    plt.xlabel('Cross-validation Folds')
    plt.xticks(rotation=45)
    plt.legend(loc='lower right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig('performance_metrics.png')
    plt.show()
    
    return df

def generate_confusion_matrix():
    # Example confusion matrix (replace with actual confusion matrix from main.py)
    cm = np.array([[50, 10], [8, 90]])
    labels = ['Class 0', 'Class 1']
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    plt.show()

def generate_summary_table():
    summary_data = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-score'],
        'Mean': [0.88, 0.86, 0.84, 0.85],
        'Std Dev': [0.02, 0.02, 0.03, 0.02]
    }
    
    df_summary = pd.DataFrame(summary_data)
    print(df_summary)
    df_summary.to_csv('performance_summary.csv', index=False)
    return df_summary

if __name__ == "__main__":
    df_metrics = generate_performance_graphs()
    generate_confusion_matrix()
    df_summary = generate_summary_table()
