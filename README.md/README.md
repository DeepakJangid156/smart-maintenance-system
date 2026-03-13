# Industrial Machine Health Monitor

A Predictive Maintenance Dashboard built with Python, Machine Learning, and Streamlit.

## Features

* Live sensor simulation (temperature, vibration, pressure)
* Machine failure prediction using Random Forest
* Industrial gauge meters
* Machine health score
* Failure risk indicator
* Sensor trend graphs
* Auto-updating dashboard

## Tech Stack

* Python
* Streamlit
* Scikit-learn
* Pandas
* NumPy
* Plotly

## Installation

Clone the repository

```
git clone https://github.com/YOUR_USERNAME/Smart-maintenance-system.git
```

Go into the project folder

```
cd Smart-maintenance-system
```

Install dependencies

```
pip install -r requirements.txt
```

Run the dashboard

```
python -m streamlit run dashboard/app.py
```

## Project Structure

```
dashboard/      -> Streamlit dashboard  
src/            -> ML training scripts  
models/         -> Trained model  
data/           -> Sensor data  
```

## Author

Deepak Jangid

## Dashboard

![Dashboard](images/dashboard.png)