import pandas as pd 
from sklearn.datasets import load_iris
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target
print(df.head())
print(df.shape)

from sklearn.model_selection import train_test_split
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)
print("Train size:", X_train.shape)
print("Test size:", X_test.shape)

from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(
n_estimators=100, 
random_state=42
)

model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

sample = X_test.iloc[[0]]
prediction = model.predict(sample)
print("Predicted class:", prediction)

new_data = [[5.1, 3.5, 1.4, 0.2]] 
print("Prediction for new data:", model.predict(new_data))