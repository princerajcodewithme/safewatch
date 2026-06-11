# 🛡️ SafeWatch — AI-Powered Women Safety Surveillance System

> Real-time multi-modal AI surveillance system that detects threats to women using deep learning, computer vision, and automated alerting.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![React](https://img.shields.io/badge/React-18-cyan)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 About

SafeWatch is a semester project built at **NIT Delhi** that converts any standard webcam or IP camera into an intelligent real-time safety monitor. The system detects potential threats to women by analyzing gender composition, violent actions, weapon proximity, time of day, and location — generating a live 0–100% risk score and dispatching SMS alerts automatically.

---

## 🤖 AI Models

| Model | Purpose | Dataset | Accuracy |
|-------|---------|---------|---------|
| **YOLOv8n** | Person & Weapon Detection | COCO (pretrained, 80 classes) | ~50.5 mAP |
| **MobileNetV2 (Custom)** | Gender Classification | UTKFace (22,634 images) | **87.37%** |
| **MobileNetV2 (Custom)** | Violence Detection | Real Life Violence (27,580 frames) | **91.11%** |
| **Caffe Gender Net** | Gender Backup | Adience (pretrained) | ~88% |

---

## 📊 Model Performance

### Gender Classifier (UTKFace)
Test Accuracy : 87.37%
Precision     : 82.56%
Recall        : 94.76%
F1 Score      : 88.24%
AUC-ROC       : 0.9526

### Violence Action Classifier (Real Life Violence Situations)
Test Accuracy : 91.11%
Precision     : 93.27%
Recall        : 88.49%
F1 Score      : 90.82%
AUC-ROC       : 0.9684
False Positive Rate : 6.3%

---

## ⚙️ Risk Engine — 6 Factors

| Factor | Max Score | Condition |
|--------|-----------|-----------|
| Woman surrounded by men | +50% | Female + ≥5 males |
| Violence detected | +40% | Action classifier alert |
| Weapon very close | +40% | Proximity ratio < 0.3 |
| Woman with 3-4 men | +35% | Female + 3-4 males |
| Woman alone at night | +30% | Female only, 11PM–4AM |
| Night time base risk | +15% | Hour ≥ 21 or ≤ 5 |

> Alert threshold: **70%** → SMS dispatched automatically

---

## 🛠️ Tech Stack

### Backend
- **Python + Flask** — Web server, camera streaming
- **OpenCV** — Camera access, frame annotation, face detection
- **PyTorch + Torchvision** — Custom model training and inference
- **Ultralytics YOLOv8** — Real-time object detection
- **Fast2SMS API** — Automated SMS alerts

### Frontend
- **React.js** — Interactive dashboard
- **Leaflet.js + OpenStreetMap** — Danger zone mapping (free, no API key needed)
- **HTTP Polling** — Real-time risk updates every 800ms

---

## 🚀 Setup & Run

### Prerequisites
- Python 3.10+
- Node.js 18+
- Webcam

### Backend
```bash
cd backend
pip install flask flask-cors ultralytics opencv-python torch torchvision numpy requests
python app.py
```

### Frontend
```bash
cd frontend
npm install
npm start
```

Open `http://localhost:3000` → Click **Start Monitoring**

---

## 📁 Project Structure
safewatch/
├── backend/
│   ├── app.py                     # Flask server + video streaming
│   ├── detector.py                # Main AI pipeline
│   ├── alert.py                   # SMS alert system
│   ├── train_model.py             # Violence model training
│   ├── train_gender_model.py      # Gender model training
│   ├── extract_frames.py          # Dataset frame extraction
│   ├── prepare_gender_dataset.py  # UTKFace dataset preparation
│   ├── yolov8n.pt                 # YOLOv8 pretrained weights
│   ├── gender_classifier.pth      # Custom trained gender model
│   ├── action_classifier.pth      # Custom trained violence model
│   └── gender_net.caffemodel      # Caffe backup gender model
└── frontend/
└── src/
├── App.js                 # Main dashboard
├── MapComponent.jsx       # Danger zone map
└── InfoPage.jsx           # Documentation page

---

## 📱 Dashboard Features

- 🎥 **Live annotated video** — Pink boxes (female), Cyan (male), Red (weapons)
- 📊 **Real-time risk bar** — Green to red gradient with moving pointer
- 🗺️ **Danger zone map** — 14 high-risk zones in Delhi with GPS proximity alerts
- 📋 **Incident history** — Timestamped log of all detections
- 🚨 **Auto SMS alert** — Dispatched when risk ≥ 70%
- 🌙 **Night mode** — Automatic risk boost 9PM–5AM
- ℹ️ **Info page** — Full system documentation for users

---

## 🔬 Training Details

### Datasets
| Dataset | Source | Size | Use |
|---------|--------|------|-----|
| UTKFace | Kaggle | 22,634 images | Gender training |
| Real Life Violence Situations | Kaggle | 27,580 frames (from 2,000 videos) | Violence training |
| COCO | Ultralytics | 118k images | YOLOv8 pretrained |

### Split
Train : 70%    Val : 15%    Test : 15%

### Hyperparameters
Optimizer  : Adam (lr=0.001)
Scheduler  : StepLR (step=5, gamma=0.5)
Batch Size : 32
Epochs     : 15
Dropout    : 0.3 / 0.2
Image Size : 224 × 224
Framework  : PyTorch 2.x
Hardware   : CPU (Intel)

## 🔁 System Pipeline
Camera Frame
↓
YOLOv8n → Detect persons + weapons
↓
MobileNetV2 → Classify gender (Male/Female) per person
↓
MobileNetV2 → Classify action (Danger/Safe) for full frame
↓
Proximity Engine → Calculate weapon-to-person distance ratio
↓
Risk Engine → Combine 6 factors → 0-100% score
↓
≥ 70% → SMS Alert dispatched

---

## Author
Prince Raj

## ⚠️ Limitations

- Gender detection degrades in low lighting conditions
- Cannot distinguish family members from strangers visually
- Single camera deployment limits spatial coverage
- SMS alerting requires active internet connectivity

## 🔮 Future Scope

- Pose estimation for body language analysis (MediaPipe/OpenPose)
- Multi-camera CCTV network integration
- Mobile SOS companion app for women
- Audio distress detection (scream classification)
- Edge deployment via knowledge distillation
- Night-time IR camera adaptation
