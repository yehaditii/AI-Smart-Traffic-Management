# AI-Powered Smart Traffic Control System 🚦

An AI-based traffic management system that uses computer vision to detect and track vehicles, estimate traffic density, and support adaptive traffic signal control.

The goal is to develop a smart traffic control prototype that can analyse traffic conditions in real time and allocate green-light duration based on congestion.

## Project Overview

Traditional traffic signals often operate using fixed time intervals, regardless of the actual traffic conditions on each road.

This project explores an AI-powered approach where vehicle detection and traffic density estimation can help make traffic signal timing more responsive to changing traffic conditions.

The system currently uses YOLO11, ONNX Runtime, OpenCV and ByteTrack-based tracking to process traffic video.

## System Architecture

```text
          Traffic Video / Camera
                   |
                   v
             OpenCV
          Frame Processing
                   |
                   v
             YOLO11 Model
          Vehicle Detection
                   |
                   v
             ByteTrack
          Vehicle Tracking
                   |
                   v
         Traffic Density Analysis
                   |
                   v
        Adaptive Traffic Algorithm
                   |
                   v
          Traffic Signal Control
                   |
                   v
              Arduino
          (Planned Hardware)
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Video processing and visualisation |
| YOLO11 | Vehicle detection |
| ONNX Runtime | Optimised model inference |
| NumPy | Numerical operations |
| ByteTrack | Multi-object tracking |
| Arduino | Planned traffic signal hardware |

## Current Features

- Vehicle detection using YOLO11.
- Detection of cars, motorcycles, buses and trucks.
- ONNX Runtime CPU inference.
- Frame processing using OpenCV.
- Four-tile image processing to improve detection of smaller vehicles.
- Confidence-based filtering and Non-Maximum Suppression.
- Vehicle tracking with persistent tracking IDs.
- Initial road-specific polygon regions.
- Traffic density classification into Low, Medium and High.
- Live vehicle count and FPS display.

## Traffic Density Estimation

The current prototype divides the traffic scene into four configurable road regions.

Vehicles are assigned to a region based on the centre of their detected bounding box.

Initial density thresholds:

| Vehicle Count | Density |
|---|---|
| 0–4 | Low |
| 5–10 | Medium |
| Above 10 | High |

These thresholds are experimental and will be calibrated using actual traffic observations.

## Project Structure

```text
AI-Smart-Traffic-Management/
│
├── video_detection.py
├── vehicle_detection.py
├── traffic_density.py
├── traffic_logic.py
├── camera_test.py
├── frame_info.py
├── draw_on_frame.py
├── check_video.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

Additional model weights and traffic video files are kept outside the Git repository.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/yehaditii/AI-Smart-Traffic-Management.git
cd AI-Smart-Traffic-Management
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install opencv-python numpy onnxruntime supervision
```

The project also uses a `trackers` module that provides the `ByteTrackTracker` interface. Make sure that module is available in your Python environment before running the tracking script.

### 4. Add the required files

Place the following files in the project directory:

- A compatible YOLO11 ONNX model named `yolo11l.onnx`.
- A traffic video named `traffic_video.mp4`.

Model weights and video files are not included in this repository.

### 5. Run the project

```bash
python video_detection.py
```

Press `Q` to close the video window.

## Development Roadmap

- [x] Python and OpenCV environment setup
- [x] Video input and frame processing
- [x] YOLO11 vehicle detection
- [x] ONNX Runtime integration
- [x] Multi-tile detection
- [x] Vehicle tracking integration
- [x] Initial traffic density estimation
- [ ] Calibrate road-specific detection regions
- [ ] Improve detection accuracy and processing speed
- [ ] Develop adaptive green-light timing
- [ ] Integrate Arduino-based traffic lights
- [ ] Develop a traffic monitoring dashboard
- [ ] Add traffic analytics and reporting

## Future Scope

The planned system will include:

- Adaptive traffic signal timing based on traffic density.
- Vehicle queue estimation.
- Emergency vehicle priority simulation.
- Real-time traffic monitoring dashboard.
- Arduino-based miniature traffic signal prototype.
- Traffic statistics and historical analysis.

## Current Limitations

- Vehicle detection accuracy can vary with camera angle, distance and lighting.
- Small and partially occluded vehicles may be missed.
- Road-specific regions require calibration for the selected camera view.
- CPU inference can limit processing speed.
- Traffic density thresholds are preliminary.

## Project Status

**Currently in development.**

The present implementation focuses on vehicle detection, tracking and traffic density estimation. Adaptive signal control, hardware integration and dashboard development are planned next.

## Author

**Aditi Jha**

Electronics and Communication Engineering

GitHub: [@yehaditii](https://github.com/yehaditii)

---

*Built as an AI-powered smart traffic management engineering project.*