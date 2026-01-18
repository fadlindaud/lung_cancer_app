import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv('survey lung cancer.csv')

# Standardise column names (all uppercase)
df.columns = df.columns.str.upper()

# -------------------------------
# 2. Understand the dataset
# -------------------------------
print(df.head())
print(df.shape)          # rows, columns
print(df.columns)        # column names
print(df.dtypes)         # data types

# -------------------------------
# 3. Data cleaning
# -------------------------------
# Check and remove duplicate records
print('Total duplicate rows:', df.duplicated().sum())
data = df.drop_duplicates()
# FIX column name issues (hidden spaces, weird characters) 
df.columns = (
    df.columns
    .str.strip()          # remove leading/trailing spaces
    .str.upper()          # make all caps
    .str.replace(' ', '_')  # replace spaces with underscore
)

# Check missing values
print('Missing values per column:\n', data.isnull().sum())

# -------------------------------
# 4. Data normalization (AGE)
# -------------------------------
normalized_data = data.copy()

scaler = MinMaxScaler()
normalized_data['NORMALIZED_AGE'] = scaler.fit_transform(
    normalized_data[['AGE']]
)

print(normalized_data[['AGE', 'NORMALIZED_AGE']].head())

# -------------------------------
# 5. Age binning (categorisation)
# -------------------------------
bins = [20, 40, 60, 100]
labels = ['Young', 'Middle-aged', 'Old']

# Keep original AGE column, create AGE_GROUP
normalized_data['AGE_GROUP'] = pd.cut(
    normalized_data['AGE'],
    bins=bins,
    labels=labels
)

# -------------------------------
# 6. One-hot encoding (categorical to numeric)
# -------------------------------
encoded_data = pd.get_dummies(
    normalized_data,
    columns=['GENDER', 'AGE_GROUP', 'LUNG_CANCER'],
    dtype=int
)

# Reorder columns: Gender F/M, AGE, NORMALIZED_AGE, Age Groups, rest
cols_order = [
    'GENDER_F', 'GENDER_M', 'AGE', 'NORMALIZED_AGE',
    'AGE_GROUP_Young', 'AGE_GROUP_Middle-aged', 'AGE_GROUP_Old'
] + [c for c in encoded_data.columns if c not in [
    'GENDER_F', 'GENDER_M', 'AGE', 'NORMALIZED_AGE',
    'AGE_GROUP_Young', 'AGE_GROUP_Middle-aged', 'AGE_GROUP_Old'
]]

encoded_data = encoded_data[cols_order]

# -------------------------------
# 7. Export preprocessed dataset
# -------------------------------
encoded_data.to_csv('lung_cancer_preprocessed_data.csv', index=False)
print('Preprocessed dataset saved successfully.')


# -------------------------------
# 8. Import preprocessed dataset for analysis
# -------------------------------
df = pd.read_csv('lung_cancer_preprocessed_data.csv')
print(df.head())

# -------------------------------
# 9. Mean, Variance, Standard Deviation
# -------------------------------
# Automatically select age-related columns
age_cols = [col for col in df.columns if 'AGE_GROUP' in col or col == 'NORMALIZED_AGE']

# Columns for age stats
age_numeric_col = 'AGE'  # original AGE
age_group_cols = [col for col in df.columns if 'AGE_GROUP' in col]  # one-hot groups

######## AGE ######## 

# Calculate mean, variance, and standard deviation for original AGE
age_mean = df[age_numeric_col].mean()
age_variance = df[age_numeric_col].var(ddof=0)
age_std = df[age_numeric_col].std(ddof=0)

print('Descriptive statistics for AGE (original):')
print(f"Mean: {age_mean:.3f}")
print(f"Variance: {age_variance:.3f}")
print(f"Standard Deviation: {age_std:.3f}")

######## AGE GROUPS ########

# Calculate mean, variance, and standard deviation for age groups
age_group_means = df[age_group_cols].mean()
age_group_variance = df[age_group_cols].var(ddof=0)
age_group_std = df[age_group_cols].std(ddof=0)

print('\nDescriptive statistics for AGE GROUPS (one-hot encoded):')
print('Mean values:')
print(age_group_means)
print('\nVariance values:')
print(age_group_variance)
print('\nStandard deviation values:')
print(age_group_std)


######## GENDER ######## 

# Gender-related columns
gender_cols = ['GENDER_M', 'GENDER_F']   # adjust if your column names differ

# Calculate mean, variance, and standard deviation
gender_means = df[gender_cols].mean()
gender_variance = df[gender_cols].var()
gender_std = df[gender_cols].std()

print('\nMean values for gender-related columns:')
print(gender_means)

print('\nVariance for gender-related columns:')
print(gender_variance)

print('\nStandard deviation for gender-related columns:')
print(gender_std)

######## LUNG CANCER ######## 

# Lung cancer column after one-hot encoding
lung_col = 'LUNG_CANCER_YES'

# Calculate mean, variance, and standard deviation
lung_mean = df[lung_col].mean()
lung_variance = df[lung_col].var(ddof=0)
lung_std = df[lung_col].std(ddof=0)

print('Lung cancer statistics:')
print(f"Mean: {lung_mean:.3f}")
print(f"Variance: {lung_variance:.3f}")
print(f"Standard Deviation: {lung_std:.3f}")

# -------------------------------
# 10. Mode
# -------------------------------
mode_cols = ['AGE', 'AGE_GROUP_Young', 'AGE_GROUP_Middle-aged', 'AGE_GROUP_Old',
             'GENDER_F', 'GENDER_M', 'LUNG_CANCER_NO', 'LUNG_CANCER_YES']

mode_values = df[mode_cols].mode().iloc[0]  # take the first mode if multiple
print("Mode values for key columns:")
print(mode_values)

# -------------------------------
# 11. Describingn Data (Columns)
# -------------------------------

# Numeric columns only
numeric_cols = ['AGE', 'AGE_GROUP_Young', 'AGE_GROUP_Middle-aged', 'AGE_GROUP_Old',
                'GENDER_F', 'GENDER_M', 'LUNG_CANCER_NO', 'LUNG_CANCER_YES']

desc = df[numeric_cols].describe()
print("\nDescriptive statistics:")
print(desc)

# -------------------------------
# 12. Boxplot
# -------------------------------
plt.figure(figsize=(8,5))
sns.boxplot(y=df['AGE'])
plt.title('Boxplot of AGE')
plt.ylabel('AGE')
plt.savefig('boxplot_age.png')
plt.show()

# -------------------------------
# 13. Correlation & Heatmap
# -------------------------------

# Automatically select numeric columns only
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
print("Numeric columns used for correlation:", numeric_cols)

# Compute correlation matrix
correlation_matrix = df[numeric_cols].corr()

# Create heatmap figure safely
fig, ax = plt.subplots(figsize=(16, 12))

sns.heatmap(
    correlation_matrix,
    ax=ax,
    cmap='coolwarm',
    annot=False,      # set True if you want numbers
    linewidths=0.5
)

ax.set_title('Correlation Heatmap of Lung Cancer Dataset')
fig.tight_layout()

# Save figure to working directory
fig.savefig('correlation_heatmap.png')
print("Heatmap saved as 'correlation_heatmap.png'")

# Show plot
plt.show()








