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
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.4, random_state = 0)


# Feature Scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)


from sklearn.svm import SVC
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data = load_iris()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

classifier = SVC(kernel='linear')
classifier.fit(X_train, y_train)

y_pred = classifier.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))


from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

tp = np.sum(np.logical_and(y_test == 1, y_pred == 1))
 
tn = np.sum(np.logical_and(y_test == 0, y_pred == 0))
 
fp = np.sum(np.logical_and(y_test == 1, y_pred == 0))

fn = np.sum(np.logical_and(y_test == 0, y_pred== 1))

# Sensitivity, hit rate, recall, or true positive rate
tpr = tp/(tp+fn)
# Specificity or true negative rate
tnr = tn/(tn+fp) 
# Precision or positive predictive value
ppv = tp/(tp+fp)
# Negative predictive value
npv = tn/(tn+fn)
# Fall out or false positive rate
fpr = fp/(fp+tn)
# False negative rate
fnr = fn/(tp+fn)
# False discovery rate
fdr = fp/(tp+fp)

# Overall accuracy
acc = (tp+tn)/(tp+fp+fn+tn)

from sklearn.metrics import confusion_matrix

if tp > 0:
    precision = float(tp) / (tp + fp)
    recall = float(tp) / (tp + fn)

print('\nConfusion matrix for Logistic Regression Classifier:\n', confusion_matrix(y_test, y_pred))
print('\nTrue Positive : %d' % (tp))
print('\nTrue Negative : %d' % (tn))
print('\nFalse Positive : %d' % (fp))
print('\nFalse Negative : %d' % (fn))
print('\nSensitivity, hit rate, recall, or true positive rate : %f' % (tpr))
print('\nSpecificity or true negative rate : %f' % (tnr))
print('\nPrecision or positive predictive value : %f' % (ppv))
print('\nNegative predictive value : %f' % (npv))
print('\nFall out or false positive rate: %f' % (fpr))
print('\nFalse negative rate : %f' % (fnr))
print('\nFalse discovery rate : %f' % (fdr))
print('\nPrecision : %f' % (precision))
print('\nRecall : %f' % (recall))
print('\nOverall accuracy for Classifier : %f' % (acc))