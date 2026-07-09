import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

predf = pd.read_csv('clustering_data.csv', low_memory=False)
predf['Latitude'] = pd.to_numeric(predf['Latitude'], errors='coerce')
predf['Longitude'] = pd.to_numeric(predf['Longitude'], errors='coerce')
df = predf[predf.iloc[:, 8] == 'TELANGANA'].copy()
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    mean_val = df[col].mean()
    df.loc[:, col] = df[col].fillna(mean_val)

# removing outliers by removing the values that have above 3.5 or below -3.5 z score 
def modifiedzscore(column):
    for value in column:
        

# now you have the dataframe as you would like
# you need to scale your data and plot it
# you then need to apply k means clustering to your data points to identify clusters within your state
# lattitudes = df.iloc[:, 9]
# longitudes = df.iloc[:, 10]

# plt.scatter(lattitudes, longitudes, marker='o')
# plt.xlabel("Latittudes")
# plt.ylabel("Longitudes")
# plt.title("Geographical Scatter Plot")
# plt.axis("equal")
# plt.show()