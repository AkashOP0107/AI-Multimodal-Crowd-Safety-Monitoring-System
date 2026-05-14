"""
Generate dummy placeholder model weights for local development/testing.

These are NOT trained models — they produce random/constant outputs.
Replace with real trained models for production use.

Usage:
    python scripts/generate_dummy_weights.py
"""

import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier

os.makedirs("weights", exist_ok=True)

# --- panic_classifier.pkl ---
# Input: [motion_magnitude_mean, motion_direction_variance, fall_detected]  (3 features)
# Output: 0=NORMAL, 1=SUSPICIOUS, 2=PANIC
X_panic = np.array([
    [0.0, 0.0, 0],
    [5.0, 1.0, 0],
    [15.0, 5.0, 1],
])
y_panic = np.array([0, 1, 2])
panic_clf = RandomForestClassifier(n_estimators=10, random_state=42)
panic_clf.fit(X_panic, y_panic)
joblib.dump(panic_clf, "weights/panic_classifier.pkl")
print("Created weights/panic_classifier.pkl")

# --- risk_rf.pkl ---
# Input: [density_per_m2, encoded_level, encoded_panic, mag_mean, dir_var, fall_detected, occupancy_ratio]  (7 features)
# Output: 0=SAFE, 1=WARNING, 2=DANGER, 3=CRITICAL
X_risk = np.array([
    [0.5, 0, 0, 0.0, 0.0, 0, 0.1],
    [1.5, 1, 0, 2.0, 0.5, 0, 0.3],
    [3.0, 2, 1, 8.0, 2.0, 0, 0.6],
    [5.0, 3, 2, 15.0, 5.0, 1, 0.9],
])
y_risk = np.array([0, 1, 2, 3])
risk_clf = RandomForestClassifier(n_estimators=10, random_state=42)
risk_clf.fit(X_risk, y_risk)
joblib.dump(risk_clf, "weights/risk_rf.pkl")
print("Created weights/risk_rf.pkl")

print("\nDone. These are dummy models for development only.")
print("YOLOv8 weights (yolov8n.pt) are downloaded automatically by ultralytics on first run.")
