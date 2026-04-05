import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix

# Importing the dataset
dataset = pd.read_csv('data1.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

from sklearn.impute import SimpleImputer
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
imputer.fit(X[:, 1:50])
X[:, 1:50] = imputer.transform(X[:, 1:50])

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

from sklearn.linear_model import LogisticRegression
classifier = LogisticRegression(random_state=0, max_iter=300)
classifier.fit(X_train, y_train)

y_pred = classifier.predict(X_test)

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

tn = cm[0, 0]
fp = cm[0, 1]
fn = cm[1, 0]
tp = cm[1, 1]

tpr = tp/(tp+fn)
tnr = tn/(tn+fp)
ppv = tp/(tp+fp)
npv = tn/(tn+fn)
fpr = fp/(fp+tn)
fnr = fn/(tp+fn)
fdr = fp/(tp+fp)
acc = (tp+tn)/(tp+fp+fn+tn)

print('\nConfusion Matrix:\n', cm)
print('\nTrue Positive :', tp)
print('True Negative :', tn)
print('False Positive :', fp)
print('False Negative :', fn)

print('\nSensitivity (Recall) :', tpr)
print('Specificity :', tnr)
print('Precision :', ppv)
print('Negative Predictive Value :', npv)
print('False Positive Rate :', fpr)
print('False Negative Rate :', fnr)
print('False Discovery Rate :', fdr)
print('Overall Accuracy :', acc)
