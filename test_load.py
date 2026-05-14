import logging
from src.models import SystemConfig, EventMetadata
from datetime import datetime, timezone
import json
from src.density import CrowdDensityAgent
from src.panic import PanicDetectionAgent
from src.risk import RiskPredictionAgent

logging.basicConfig(level=logging.DEBUG)

print("Loading config")
with open("config/config.json", "r") as f:
    config = SystemConfig(**json.load(f))

print("Loading Density Agent")
try:
    density_agent = CrowdDensityAgent(
        model_path=config.yolo_weights,
        confidence_threshold=config.confidence_threshold,
    )
    print("Density Agent loaded")
except Exception as e:
    print(f"Density Agent failed: {e}")

print("Loading Panic Agent")
try:
    panic_agent = PanicDetectionAgent(model_path=config.behaviour_model)
    print("Panic Agent loaded")
except Exception as e:
    print(f"Panic Agent failed: {e}")

print("Loading Risk Agent")
try:
    risk_agent = RiskPredictionAgent(model_path=config.risk_model)
    print("Risk Agent loaded")
except Exception as e:
    print(f"Risk Agent failed: {e}")
