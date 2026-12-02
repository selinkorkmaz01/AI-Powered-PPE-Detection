# AI-Powered PPE Detection

A computer vision project developed by Selin Korkmaz during her software engineering internship. The application monitors personal protective equipment (PPE) using live camera footage and helps identify potential workplace safety violations.

## Features

- Live monitoring with a webcam or an IP camera (RTSP/HTTP).
- Person, safety vest and hard hat detection using YOLO models.
- Different PPE checks for standing and seated/partially visible people.
- Frame-based decision smoothing and configurable detection thresholds.
- Local violation snapshots and a Streamlit monitoring interface.
- Automatic CPU, Apple MPS or NVIDIA CUDA device selection.

## Technologies

Python, YOLO (Ultralytics), OpenCV, PyTorch, NumPy and Streamlit.

## Local setup

1. Clone or download this repository and open its folder in a terminal.
2. Create a virtual environment (Python 3.12 or 3.13 is a suggested starting point).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

3. Place the compatible PPE model weights (`best.pt`) and YOLOv8 person model weights (`yolov8n.pt`) in the same directory as `app.py`. The original PPE weights are not distributed in this repository. Obtain them from an authorized source; an arbitrary model may not provide compatible classes. Ultralytics can normally download `yolov8n.pt` automatically when needed.
4. Start the application:

```bash
python -m streamlit run app.py
```

5. Open http://localhost:8501 and select your camera. Allow camera access when prompted.

## Limitations

This is a prototype, not a certified safety system. Detection can be affected by lighting, camera angle, occlusion and clothing that resembles safety equipment. Standing/seated decisions use visual heuristics. Shoe detection depends on model class support; the optional image-processing fallback is experimental and does not reliably classify safety footwear. Multi-person temporal decisions are limited by the lack of persistent person IDs. No formal accuracy benchmark is claimed.

## Privacy

Violation images are saved locally in `ihlal_kayitlari/`. Personal images, camera recordings, private credentials and model weights are excluded from this repository. Use cameras only with appropriate authorization.

## Author

Selin Korkmaz — Software Engineering Student
