"""Script to generate and visualize a confusion matrix from model prediction CSV files."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import csv

# Load the CSV file
file_path = './infrared/wcs-cct/5-way,10-shot/'
file_name = 'vit-origin(10shot_test)'
df = pd.read_csv(file_path+file_name+'.csv')

# Build the confusion matrix
confusion_matrix = pd.crosstab(df['GT'], df['pred_label'], rownames=['Actual'], colnames=['Predicted'], margins=True)

# Plot the confusion matrix
plt.figure(figsize=(10, 7))
sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.savefig(file_path+file_name+'.png')
plt.show()

# Print the confusion-matrix data
print(confusion_matrix)
confusion_matrix.to_csv(file_path+file_name+'(CM).csv')