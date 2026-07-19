# Spotify Hit Song Predictor - Frontend

This frontend is a simple web UI that calls a backend API to predict whether a song is a **Hit**.

## What’s included
- Static frontend (HTML/CSS/JS) that lets you enter audio attributes.
- Sends a JSON request to `http://localhost:8000/predict`.

## Run
1. Start the backend (FastAPI) on port `8000`.
2. Open `frontend/index.html` in your browser.

If you want to serve it via a local server (recommended for CORS), run:
```bash
python3 -m http.server 5173
```
Then open:
- http://localhost:5173/index.html

