import numpy as np
import pandas as pd

print("Loading Dataset...")

dataset = pd.read_csv(r'C:\Users\manoj\Downloads\ML1\data1.csv')

# Reduce dataset size for faster training
dataset = dataset.sample(100000, random_state=0)

print("Dataset Loaded")
print("Dataset Shape:", dataset.shape)

X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values


from sklearn.preprocessing import LabelEncoder

labelencoder_X = LabelEncoder()
X[:, 1] = labelencoder_X.fit_transform(X[:, 1])

labelencoder_X = LabelEncoder()
X[:, 8] = labelencoder_X.fit_transform(X[:, 8])

labelencoder_y = LabelEncoder()
y = labelencoder_y.fit_transform(y)


from sklearn.impute import SimpleImputer
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
X[:, 1:11] = imputer.fit_transform(X[:, 1:11])


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.6, random_state=0)

print("Dataset Split Completed")


from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

print("Feature Scaling Done")


from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
lda = LinearDiscriminantAnalysis(n_components=1)

X_train = lda.fit_transform(X_train, y_train)
X_test = lda.transform(X_test)

print("LDA Completed")


from sklearn.neural_network import MLPClassifier

print("Training Neural Network Model...")

classifier = MLPClassifier(hidden_layer_sizes=(13,13,13), max_iter=200, random_state=42)

classifier.fit(X_train, y_train)

print("Model Training Completed")


print("Predicting...")
y_pred = classifier.predict(X_test)


from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

acc = accuracy_score(y_test, y_pred)
print("\nAccuracy:", acc)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))