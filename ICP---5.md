## Program 1

1. Delete all the outlier data for the GarageArea field (for the same data set in the use case: House Prices).
* for this task you need to plot GaurageArea field and SalePrice in scatter plot, then check which numbers are anomalies. 

Program Description:

1. In this program we need to import a given datset.
2. After importing the dataset, the data is read using various libraries.
3. The next step is to plot a scattered plot of garage area vs saleprice.
4. The outliers found in the scattered plot are to be removed.
5. By applying the quartile formula and defining a new boundary in the quartile range the outliers are removed from the dataset.
6.  After the outliers are removed, we can see that the graph shows the absence of the data points or the anomalies.

## Source Code/ program


 import matplotlib as matplotlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import Perceptron
from sklearn.linear_model import SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score
train_df = pd.read_csv("C:/Users/Devna Chaturvedi/Desktop/Summer Semester - Python/Python lesson 5/Python_Lesson5/train.csv")
plt.scatter(train_df.GarageArea, train_df.SalePrice)
plt.show()
train_df['GarageArea'].describe()

print(train_df['GarageArea'].describe())

plt.boxplot(x = train_df.GarageArea)
plt.show()

train_df.shape

print(train_df.shape)

first_quartile = train_df['GarageArea'].quantile(.25)
third_quartile = train_df['GarageArea'].quantile(.75)
IQR = third_quartile - first_quartile

new_boundary = third_quartile + 3*IQR

train_df.drop(train_df[train_df['GarageArea']>new_boundary].index,axis = 0, inplace = True)

train_df.shape

print(train_df.shape)

plt.boxplot(x = train_df.GarageArea)
plt.show()
plt.scatter(train_df.GarageArea, train_df.SalePrice)
plt.show()
nulls = pd.DataFrame(train_df.isnull().sum().sort_values(ascending=False)[:25])
nulls.column = ['Null']
nulls.index.name = 'Feature'
print(nulls)

## Output:

"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/ICP 5 Program 1.py"
count    1460.000000
mean      472.980137
std       213.804841
min         0.000000
25%       334.500000
50%       480.000000
75%       576.000000
max      1418.000000
Name: GarageArea, dtype: float64
(1460, 81)
(1457, 81)

Process finished with exit code 0


## Program 2:

2. Create Multiple Regression for the “wine quality” dataset. In this data set “quality” is the target label.
Evaluate the model using RMSE and R2 score.
https://umkc.box.com/s/ohp4ys6b1gv1qa8wxh7infnzw13vjeso 
** You need to delete the null values in the data set
** You need to find the top 3 most correlated features to the target label(quality)

## Program Description

1. In the program we need to import the dataset on wine quality and read the file using various libraries.
2. After importing the dataset we need to find the correlation of various features with the quality label.
3. By applying the correlation command we can see the correlation between the features and quality label\
fixed acidity           0.124052
volatile acidity       -0.390558
citric acid             0.226373
residual sugar          0.013732
chlorides              -0.128907
free sulfur dioxide    -0.050656
total sulfur dioxide   -0.185100
density                -0.174919
pH                     -0.057731
sulphates               0.251397
alcohol                 0.476166
4. After calculating the correlation, the next step is to find the top 3 as we can filter from the above correlations: alcohol, sulphates and citric acid.
5. Then we create a model split it into training and testing part to predict the values
the regression value is as stated in the program:LogisticRegression: 0.607480 (0.036225)

## Program/ Source Code

import pandas as pd
from pandas.plotting._matplotlib import scatter_matrix
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn import metrics, model_selection
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.preprocessing import StandardScaler

train_df = pd.read_csv(
    "C:/Users/Devna Chaturvedi/Desktop/Summer Semester - Python/Python lesson 5/Python_Lesson5/winequality-red.csv")

X = train_df.drop('quality', axis=1)
y = train_df['quality']



# Train and Test splitting of data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=50)
# Applying Standard scaling to get optimized result
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.fit_transform(X_test)
# Statistical characteristics of each numerical feature
print(train_df.describe())
# Histograms
train_df.hist(bins=10,figsize=(6, 5))
plt.show()
# Density
train_df.plot(kind='density', subplots=True, layout=(4,3), sharex=False)
plt.show()


# Create pivot_table
colum_names = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol']
df_pivot_table = train_df.pivot_table(colum_names,
               ['quality'], aggfunc='median')
print(df_pivot_table)
corr_matrix = train_df.corr()
print(corr_matrix["quality"].sort_values(ascending=False))

colum_names = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol', 'quality']
# Correlation matrix
correlations = train_df.corr()
# Plot figsize
fig, ax = plt.subplots(figsize=(10, 10))
# Generate Color Map
colormap = sns.diverging_palette(220, 10, as_cmap=True)
# Generate Heat Map, allow annotations and place floats in map
sns.heatmap(correlations, cmap=colormap, annot=True, fmt=".2f")
ax.set_xticklabels(
    colum_names,
    rotation=45,
    horizontalalignment='right'
);
ax.set_yticklabels(colum_names);
plt.show()
# Scatterplot Matrix
sm = scatter_matrix(train_df, figsize=(6, 6), diagonal='kde')
#Change label rotation
[s.xaxis.label.set_rotation(40) for s in sm.reshape(-1)]
[s.yaxis.label.set_rotation(0) for s in sm.reshape(-1)]
#May need to offset label when rotating to prevent overlap of figure
[s.get_yaxis().set_label_coords(-0.6,0.5) for s in sm.reshape(-1)]
#Hide all ticks
[s.set_xticks(()) for s in sm.reshape(-1)]
[s.set_yticks(()) for s in sm.reshape(-1)]
plt.show()
# prepare configuration for cross validation test harness
seed = 7
# prepare models
models = []
models.append(('LogisticRegression', LogisticRegression()))
# evaluate the model
results = []
names = []
scoring = 'accuracy'
for name, model in models:
   kfold = model_selection.KFold(n_splits=10, random_state=seed)
   cv_results = model_selection.cross_val_score(model, X_train, y_train, cv=kfold, scoring=scoring)
   results.append(cv_results)
   names.append(name)
   msg = "%s: %f (%f)" % (name, cv_results.mean(), cv_results.std())
   print(msg)
# boxplot algorithm comparison
fig = plt.figure()
fig.suptitle('Algorithm Comparison')
ax = fig.add_subplot(111)
plt.boxplot(results)
ax.set_xticklabels(names)
plt.show()

print(train_df.describe())
train_df['quality'].unique()
print(train_df['quality'].unique())
train_df.quality.value_counts().sort_index()
correlations = train_df.corr()['quality'].drop('quality')
print(correlations)

correlations.plot(kind='bar')
plt.show()

print(abs(correlations)>0.2)

Output:

"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/ICPPPP.py"
       fixed acidity  volatile acidity  ...      alcohol      quality
count    1599.000000       1599.000000  ...  1599.000000  1599.000000
mean        8.319637          0.527821  ...    10.422983     5.636023
std         1.741096          0.179060  ...     1.065668     0.807569
min         4.600000          0.120000  ...     8.400000     3.000000
25%         7.100000          0.390000  ...     9.500000     5.000000
50%         7.900000          0.520000  ...    10.200000     6.000000
75%         9.200000          0.640000  ...    11.100000     6.000000
max        15.900000          1.580000  ...    14.900000     8.000000

[8 rows x 12 columns]
         alcohol  chlorides  ...  total sulfur dioxide  volatile acidity
quality                      ...                                        
3          9.925     0.0905  ...                  15.0             0.845
4         10.000     0.0800  ...                  26.0             0.670
5          9.700     0.0810  ...                  47.0             0.580
6         10.500     0.0780  ...                  35.0             0.490
7         11.500     0.0730  ...                  27.0             0.370
8         12.150     0.0705  ...                  21.5             0.370

[6 rows x 11 columns]
quality                 1.000000
alcohol                 0.476166
sulphates               0.251397
citric acid             0.226373
fixed acidity           0.124052
residual sugar          0.013732
free sulfur dioxide    -0.050656
pH                     -0.057731
chlorides              -0.128907
density                -0.174919
total sulfur dioxide   -0.185100
volatile acidity       -0.390558
Name: quality, dtype: float64



LogisticRegression: 0.607480 (0.036225)

       fixed acidity  volatile acidity  ...      alcohol      quality
count    1599.000000       1599.000000  ...  1599.000000  1599.000000
mean        8.319637          0.527821  ...    10.422983     5.636023
std         1.741096          0.179060  ...     1.065668     0.807569
min         4.600000          0.120000  ...     8.400000     3.000000
25%         7.100000          0.390000  ...     9.500000     5.000000
50%         7.900000          0.520000  ...    10.200000     6.000000
75%         9.200000          0.640000  ...    11.100000     6.000000
max        15.900000          1.580000  ...    14.900000     8.000000

[8 rows x 12 columns]
[5 6 7 4 8 3]
fixed acidity           0.124052
volatile acidity       -0.390558
citric acid             0.226373
residual sugar          0.013732
chlorides              -0.128907
free sulfur dioxide    -0.050656
total sulfur dioxide   -0.185100
density                -0.174919
pH                     -0.057731
sulphates               0.251397
alcohol                 0.476166
Name: quality, dtype: float64
fixed acidity           False
volatile acidity         True
citric acid              True
residual sugar          False
chlorides               False
free sulfur dioxide     False
total sulfur dioxide    False
density                 False
pH                      False
sulphates                True
alcohol                  True
Name: quality, dtype: bool

Process finished with exit code 0




