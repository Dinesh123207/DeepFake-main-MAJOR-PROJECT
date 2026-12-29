<p align="center">
  <img src="./assets/readme-hero.svg" width="100%" alt="DeepFake-main-MAJOR-PROJECT — Project Banner" />
</p>

# DeepFake Detection Web Application

## Detailed Summary

Flask-based web application for detecting manipulated/deepfake images and videos using an **ensemble of deep learning models** (`EfficientNet-B7`, PyTorch, `timm`) paired with OpenCV frame processing, Plotly/Matplotlib confidence visualizations, drag-and-drop uploads, light/dark UI toggle, and optional Gemini (`google-generativeai`) analysis.

## Architecture / Flow Diagram

```mermaid
flowchart LR
  USER["User Upload (Image / Video)"] --> FLASK["Flask Server (app.py)"]
  FLASK --> CV["OpenCV / Pillow Frame Preprocessing"]
  CV --> MODEL["DeepFake Ensemble (deepfake_model.py / EfficientNet-B7)"]
  MODEL --> GEM["Optional Gemini Summary (google-generativeai)"]
  MODEL --> VIZ["Matplotlib / Plotly Charts"]
  VIZ --> UI["Templates + Static UI (templates/, static/)"]
```

## Process Flow

```mermaid
flowchart TD
  A["1. User uploads image or video via drag-and-drop UI"] --> B["2. Flask validates file & extracts frames via OpenCV/Pillow"]
  B --> C["3. PyTorch / EfficientNet-B7 / timm models score authenticity"]
  C --> D["4. Aggregate ensemble confidence & build donut/bar charts"]
  D --> E["5. Render detailed authenticity report in responsive web UI"]
```

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend Web** | Python, Flask, python-dotenv |
| **Deep Learning** | PyTorch, torchvision, `efficientnet_pytorch`, `timm` |
| **Vision & Charts** | OpenCV, Pillow, NumPy, Matplotlib, Plotly |
| **AI Assist** | `google-generativeai` |
| **Frontend** | HTML templates, CSS, JavaScript (`static/`, `templates/`) |

## Getting Started

```bash
pip install -r requirements.txt
bash download_weights.sh
python app.py
```

> **Note:** Original preview asset `images/1.png` and sample GIFs (`faceswap.gif`, `deepfakes.gif`, `faceshifter.gif`, `ex_neuraltextures.png`) remain in the repo root.
