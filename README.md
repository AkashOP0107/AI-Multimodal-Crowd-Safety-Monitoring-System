# AI Crowd Safety Monitor

A Streamlit dashboard for real-time AI crowd safety monitoring.

## Features
- **Profile Configuration**: Set up your contact details for notifications.
- **Video Sources**: Upload video files, use live webcams, or connect to RTSP streams.
- **Live Analysis**: Monitors crowd density, detects panic behaviour, and evaluates risk levels.
- **Safety Report**: Generates a comprehensive summary with insights and notifications upon completion.

## Setup

1. Create a virtual environment and install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configuration
   - Check `config/config.json` for model paths, thresholds, and other settings.

## Running the App

Start the Streamlit dashboard by running:

```bash
$env:PYTHONPATH="."
streamlit run app.py --server.runOnSave false
```

On Linux/macOS, run:
```bash
PYTHONPATH="." streamlit run app.py --server.runOnSave false
```
