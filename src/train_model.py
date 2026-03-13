import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# load dataset
data = pd.read_csv("data/sensor_data.csv")

# features (inputs)
X = data[['temperature','vibration','pressure']]

# target (output)
y = data['failure']

# split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# create model
model = RandomForestClassifier()

# train model
model.fit(X_train, y_train)

# predictions
predictions = model.predict(X_test)

# accuracy
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# save model
joblib.dump(model, "models/failure_model.pkl")

print("Model saved successfully!")