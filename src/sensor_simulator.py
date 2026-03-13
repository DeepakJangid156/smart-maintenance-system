import random
import pandas as pd

data = []

for i in range(100):

    temperature = random.uniform(60,100)
    vibration = random.uniform(0.1,0.8)
    pressure = random.uniform(30,50)

    failure = 1 if temperature > 85 and vibration > 0.5 else 0

    data.append([temperature,vibration,pressure,failure])

df = pd.DataFrame(data, columns=["temperature","vibration","pressure","failure"])

df.to_csv("sensor_data.csv", index=False)

print("Sensor data generated successfully")