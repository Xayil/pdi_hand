import joblib
import numpy as np

model = joblib.load('hand_sign_model.pkl')
scaler = joblib.load("scaler.pkl")

new_sample = np.array([[0.05, 0.80, -0.001, 0.12, 0.75, -0.002, 0.18, 0.70, -0.003,
    0.20, 0.65, -0.004,
    0.22, 0.60, -0.005,
    0.25, 0.58, -0.006,
    0.28, 0.56, -0.007,
    0.30, 0.54, -0.008,
    0.32, 0.52, -0.009,
    0.35, 0.50, -0.010,
    0.40, 0.48, -0.011,
    0.45, 0.46, -0.012,
    0.50, 0.44, -0.013,
    0.55, 0.42, -0.014,
    0.60, 0.40, -0.015,
    0.65, 0.38, -0.016,
    0.70, 0.36, -0.017,
    0.75, 0.34, -0.018,
    0.80, 0.32, -0.019,
    0.85, 0.30, -0.020,
    0.90, 0.28, -0.021]])

new_sample_scaled = scaler.transform(new_sample)
prediction = model.predict(new_sample_scaled)

print(f"Predicción de la mnuestra: {prediction}")