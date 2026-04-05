import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

dataset = pd.read_csv(r'C:\Users\manoj\Downloads\ML1\data1.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

from sklearn.preprocessing import LabelEncoder
labelencoder_X = LabelEncoder()
X[:, 1] = labelencoder_X.fit_transform(X[:, 1])
#onehotencoder = OneHotEncoder(categorical_features = [1])

labelencoder_X = LabelEncoder()
X[:, 8] = labelencoder_X.fit_transform(X[:, 8])

# Encoding the Dependent Variable
labelencoder_y = LabelEncoder()
y = labelencoder_y.fit_transform(y)


from sklearn.impute import SimpleImputer
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
imputer.fit(X[:, 1:11])
X[:, 1:11] = imputer.transform(X[:, 1:11])


# Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.6, random_state = 0)


# Feature Scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

data = load_iris()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Working!")


from sklearn.metrics import classification_report, confusion_matrix

print(classification_report(y_test, y_pred))

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

# True Positive, True Negative, False Positive, False Negative
tp = np.sum(np.logical_and(y_test == 1, y_pred == 1))
tn = np.sum(np.logical_and(y_test == 0, y_pred == 0))
fp = np.sum(np.logical_and(y_test == 0, y_pred == 1))
fn = np.sum(np.logical_and(y_test == 1, y_pred == 0))

# Metrics
tpr = tp/(tp+fn) if (tp+fn)!=0 else 0
tnr = tn/(tn+fp) if (tn+fp)!=0 else 0
ppv = tp/(tp+fp) if (tp+fp)!=0 else 0
npv = tn/(tn+fn) if (tn+fn)!=0 else 0
fpr = fp/(fp+tn) if (fp+tn)!=0 else 0
fnr = fn/(tp+fn) if (tp+fn)!=0 else 0
fdr = fp/(tp+fp) if (tp+fp)!=0 else 0

precision = ppv
recall = tpr
acc = (tp+tn)/(tp+tn+fp+fn)

print('\nConfusion matrix for KNN Classifier:\n', cm)
print('\nTrue Positive : %d'%(tp))
print('\nTrue Negative : %d'%(tn))
print('\nFalse Positive : %d'%(fp))
print('\nFalse Negative : %d'%(fn))

print('\nSensitivity / Recall / TPR : %f'%(tpr))
print('\nSpecificity / TNR : %f'%(tnr))
print('\nPrecision : %f'%(precision))
print('\nNegative predictive value : %f'%(npv))
print('\nFalse positive rate : %f'%(fpr))
print('\nFalse negative rate : %f'%(fnr))
print('\nFalse discovery rate : %f'%(fdr))

print('\nOverall accuracy for Classifier : %f'%(acc))