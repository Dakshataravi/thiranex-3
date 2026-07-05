
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data/sample_dataset.csv')

print("Dataset Shape:", df.shape)
print(df.describe())

plt.figure(figsize=(6,4))
sns.histplot(df['Income'], kde=True)
plt.title('Income Distribution')
plt.savefig('output/distribution_plot.png')
plt.close()

plt.figure(figsize=(6,4))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('output/correlation_heatmap.png')
plt.close()

plt.figure(figsize=(6,4))
sns.boxplot(data=df)
plt.title('Boxplot for Outliers')
plt.savefig('output/boxplot_outliers.png')
plt.close()

sns.pairplot(df)
plt.savefig('output/pairplot.png')

with open('output/EDA_Report.txt','w') as f:
    f.write('EDA completed successfully\n')
    f.write(str(df.describe()))

print('EDA Completed Successfully')
