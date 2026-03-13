import joblib
import numpy as np

# load trained model
model = joblib.load("../models/failure_model.pkl")

print("Industrial Machine Failure Predictor")
print("------------------------------------")

# user inputs
temperature = float(input("Enter temperature: "))
vibration = float(input("Enter vibration: "))
pressure = float(input("Enter pressure: "))

# convert input into array
data = np.array([[temperature, vibration, pressure]])

# prediction
prediction = model.predict(data)

# probability
probability = model.predict_proba(data)

if prediction[0] == 1:
    print("\n⚠ WARNING: Machine Failure Likely!")
else:
    print("\n✅ Machine Operating Normally")

print("Failure Probability:", probability[0][1])