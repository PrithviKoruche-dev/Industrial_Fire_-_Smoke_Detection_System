# 🌟 Industrial Fire & Smoke Detection System (with Worker Proximity Alert)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv&logoColor=white)](https://opencv.org/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-orange?logo=ultralytics&logoColor=white)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An advanced real-time computer vision and safety analytics pipeline designed for industrial and manufacturing environments. The system integrates classical image processing (HSV-based fire detection) with state-of-the-art deep learning object tracking (YOLOv8) to monitor personnel safety, detect hazardous fires, and generate automated real-time alerts when workers get too close to fire zones.

---

## 🚀 Key Features

*   **Dual-Path Analytics Pipeline**: Runs lightweight HSV color segmentation for fire boundary detection alongside high-accuracy YOLOv8 deep learning tracking for workers.
*   **Persistent Worker Tracking**: Implements continuous tracking (`persist=True`) on personnel (`class 0`) with individual unique identification numbers (Worker IDs).
*   **Proximity Geometry Engine**: Computes real-time Euclidean distance thresholds between tracking centers of personnel and active fire hazards.
*   **Dynamic Head-Up Display (HUD)**:
    *   🟢 **SAFE STATUS**: Standard green boundaries around personnel when away from fire zones.
    *   🟡 **WARNING HUD**: Yellow warning banner when fire is detected but no worker is in immediate danger.
    *   🔴 **CRITICAL HUD**: High-visibility flashing banner + red warning boundaries and connecting lines when a worker breaches the safety radius (`< 150px`).
*   **Automated Audit Logger**: Encodes and saves the complete safety analysis feed frame-by-frame as a high-quality portfolio-ready `.mp4` video.

---

## 📊 Pipeline Architecture

```mermaid
graph TD
    A[Input Video: fire_video.mp4] --> B{Process Frame}
    
    %% HSV Path %%
    B -->|Path A| C[Gaussian Blur & HSV conversion]
    C --> D[HSV Fire Color Masking]
    D --> E[Contour Detection & Filtering]
    E --> F[Establish Fire Bounding Boxes]
    
    %% YOLO Path %%
    B -->|Path B| G[YOLOv8 Human Tracker class:0]
    G --> H[Extract Persisted Worker Bounding Boxes & IDs]
    
    %% Geometry Engine %%
    F --> I[Proximity Geometry Engine]
    H --> I
    
    I -->|Distance Calculation| J{Distance < 150px?}
    J -->|Yes| K[🔴 Critical Evacuation State]
    J -->|No| L[🟡 Secure Warning State]
    
    K --> M[Draw Red Bounding Boxes + Connect Vector]
    L --> N[Draw Green Bounding Boxes]
    
    M --> O[Overlay HUD & Render Frame]
    N --> O
    
    O --> P[cv2.imshow Preview Window]
    O --> Q[Save Output: fire_safety_analysis.mp4]
```

---

## 🛠️ Tech Stack & Requirements

*   **Python 3.8+**
*   **OpenCV (`opencv-python`)** - Frame manipulation, HSV filtering, and rendering HUD.
*   **NumPy** - High-performance numerical arrays and color thresholding vectors.
*   **Ultralytics YOLOv8** - Deep-learning tracking model (`yolov8n.pt`).

---

## 📂 Project Structure

```bash
Industrial_Fire_&_Smoke_Detection_System/
│
├── fire_smoke_detector.py      # Main industrial safety analytics script
├── yolov8n.pt                  # Pre-trained YOLOv8 Nano model weights
├── fire_video.mp4              # Source test video (industrial fire scenario)
├── fire_safety_analysis.mp4    # Processed output video with HUD and overlays
└── README.md                   # System documentation
```

---

## ⚡ Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/Industrial_Fire_&_Smoke_Detection_System.git
cd Industrial_Fire_&_Smoke_Detection_System
```

### 2. Install Dependencies
Install all required libraries using `pip`:
```bash
pip install opencv-python numpy ultralytics
```

### 3. Run the Detector
Execute the Python script to start the processing pipeline:
```bash
python fire_smoke_detector.py
```
*   Press **`q`** at any time to save progress and exit the live feed.

---

## ⚙️ Mathematical & Logical Breakdown

### 1. HSV Fire Color Segmentation
The system isolates fire colors by mapping RGB frames into the **HSV (Hue, Saturation, Value)** space, using specific threshold arrays:
```python
lower_fire = np.array([10, 100, 200], dtype=np.uint8)
upper_fire = np.array([25, 255, 255], dtype=np.uint8)
```
Contours with an area of greater than `500 px` are labeled as confirmed active hazards to reduce noise from small reflections or lights.

### 2. Proximity Calculations
For every tracked worker and every fire bounding box, the system measures Euclidean distance between their geometric centers:

$$\text{Distance} = \sqrt{(X_{\text{worker}} - X_{\text{fire}})^2 + (Y_{\text{worker}} - Y_{\text{fire}})^2}$$

If the computed distance falls below the **`SAFETY_DISTANCE_THRESHOLD`** ($150\text{ pixels}$), a hazardous collision vector is drawn and a critical alert is triggered.

---

## 📺 Demo Outcomes

After running the pipeline, check your folder for `fire_safety_analysis.mp4`. It exports a fully rendered video of the performance:
1.  **Industrial Fire Hazard**: Real-time bounding boxes around dynamic flames.
2.  **Worker Localization**: Dynamic, smooth tracker boundaries identifying individual IDs.
3.  **Proximity Visualizations**: Bright red safety alerts and evacuation banners pointing out hazard breach points.

---

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.
