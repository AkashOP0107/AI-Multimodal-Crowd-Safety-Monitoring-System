import logging
import time
from datetime import datetime, timezone
import json
from src.pipeline import run_monitoring_pipeline
from src.models import SystemConfig, EventMetadata

logging.basicConfig(level=logging.DEBUG)

with open("config/config.json", "r") as f:
    config = SystemConfig(**json.load(f))

meta = EventMetadata(
    location="Monitored Area",
    expected_capacity=100,
    area_m2=50.0,
    entry_exit_points=[],
    start_time=datetime.now(timezone.utc)
)

print("Starting pipeline test on dummy.mp4")

class DummyDashboard:
    def update(self, report):
        print(f"REPORT: risk={report.risk_score}")

run_monitoring_pipeline("dummy.mp4", meta, config, dashboard=DummyDashboard())
print("Pipeline test finished")
