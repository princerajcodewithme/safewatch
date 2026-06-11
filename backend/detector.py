"""
SafeWatch — Core Detection Engine
==================================
Models Used:
  1. YOLOv8n          — Person & weapon detection (COCO dataset)
  2. MobileNetV2      — Custom gender classifier (UTKFace, 87.37% acc)
  3. Caffe Gender Net — Backup gender classifier (Adience dataset)
  4. MobileNetV2      — Violence action classifier (RLV dataset, 91.11% acc)

Risk Factors (less sensitive version):
  - Violence action detection (50% frame threshold)
  - Gender ratio (woman surrounded by men)
  - Woman alone at night
  - Weapon proximity (graduated, reduced weights)
  - Night time boost (reduced)
  - Large group (6+ people)
"""

from ultralytics import YOLO
import cv2
import numpy as np
import datetime
import torch
import torch.nn as nn
from torchvision import transforms, models
from collections import deque

yolo_model     = YOLO("yolov8n.pt")
DANGER_OBJECTS = ["knife", "scissors", "baseball bat", "bottle", "gun"]

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

device = torch.device("cpu")

img_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def build_mobilenet(num_classes=2):
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(m.last_channel, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes)
    )
    return m

# Custom Gender Model — UTKFace trained (87.37% accuracy)
try:
    custom_gender_model = build_mobilenet(2)
    custom_gender_model.load_state_dict(
        torch.load("gender_classifier.pth", map_location=device)
    )
    custom_gender_model.eval()
    USE_CUSTOM_GENDER = True
    print("Custom gender model loaded! (UTKFace 87.37%)")
except Exception as e:
    USE_CUSTOM_GENDER = False
    print(f"Custom gender model not found: {e}")

# Caffe Gender Model — backup
try:
    gender_net  = cv2.dnn.readNetFromCaffe("gender_deploy.prototxt", "gender_net.caffemodel")
    GENDER_LIST = ["Male", "Female"]
    MODEL_MEAN  = (78.4263377603, 87.7689143744, 114.895847746)
    USE_CAFFE   = True
    print("Caffe gender model loaded! (backup)")
except:
    USE_CAFFE = False
    print("Caffe not found")

# Action Classifier — Real Life Violence dataset (91.11% accuracy)
try:
    action_model = build_mobilenet(2)
    action_model.load_state_dict(
        torch.load("action_classifier.pth", map_location=device)
    )
    action_model.eval()
    USE_ACTION_MODEL = True
    print("Action classifier loaded! (91.11%)")
except Exception as e:
    USE_ACTION_MODEL = False
    print(f"Action model not found: {e}")

gender_history = {}
action_history = deque(maxlen=15)

def smooth_gender(idx, gender):
    if idx not in gender_history:
        gender_history[idx] = deque(maxlen=25)
    gender_history[idx].append(gender)
    votes = {"Male": 0, "Female": 0}
    for g in gender_history[idx]:
        if g in votes:
            votes[g] += 1
    return max(votes, key=votes.get)

def detect_gender(face_img):
    if face_img is None or face_img.size == 0:
        return "Unknown", 0.5
    h, w = face_img.shape[:2]
    if h < 20 or w < 20:
        return "Unknown", 0.5

    if USE_CUSTOM_GENDER:
        try:
            rgb    = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            tensor = img_transform(rgb).unsqueeze(0)
            with torch.no_grad():
                out   = custom_gender_model(tensor)
                probs = torch.softmax(out, dim=1)
                idx   = out[0].argmax().item()
                conf  = float(probs[0][idx])
                return ("Female" if idx == 0 else "Male"), conf
        except:
            pass

    if USE_CAFFE:
        try:
            blob = cv2.dnn.blobFromImage(face_img, 1.0, (227,227), MODEL_MEAN, swapRB=False)
            gender_net.setInput(blob)
            preds = gender_net.forward()
            return GENDER_LIST[preds[0].argmax()], float(preds[0].max())
        except:
            pass

    try:
        gray    = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        edges   = cv2.Canny(gray, 50, 150)
        lower   = edges[int(gray.shape[0]*0.6):, :]
        density = np.sum(lower > 0) / (lower.size + 1)
        return ("Male", 0.58) if density > 0.12 else ("Female", 0.58)
    except:
        return "Unknown", 0.5

def classify_action(frame):
    if not USE_ACTION_MODEL:
        return False, 0.0
    try:
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = img_transform(rgb).unsqueeze(0)
        with torch.no_grad():
            out         = action_model(tensor)
            probs       = torch.softmax(out, dim=1)
            danger_prob = float(probs[0][0])  # 0=danger alphabetically
            return danger_prob > 0.65, danger_prob
    except:
        return False, 0.0

def get_distance_px(box1, box2):
    c1 = ((box1[0]+box1[2])//2, (box1[1]+box1[3])//2)
    c2 = ((box2[0]+box2[2])//2, (box2[1]+box2[3])//2)
    return float(np.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2))

def get_proximity_risk(dist, person_h):
    ratio = dist / max(person_h, 1)
    if   ratio < 0.3: return 40, "VERY CLOSE"
    elif ratio < 0.6: return 30, "CLOSE"
    elif ratio < 1.0: return 20, "NEARBY"
    elif ratio < 1.5: return 10, "VISIBLE"
    else:             return 0,  "FAR"

def draw_text(img, text, pos, scale=0.6, color=(255,255,255), thickness=2, bg=None):
    clean = "".join(c for c in text if ord(c) < 128)
    if not clean.strip():
        return
    (tw,th),_ = cv2.getTextSize(clean, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = pos
    if bg:
        cv2.rectangle(img,(x-2,y-th-8),(x+tw+4,y+4),bg,-1)
    cv2.putText(img, clean, (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)

def analyze_frame(frame):
    risk          = 0
    details       = []
    person_count  = 0
    female_count  = 0
    male_count    = 0
    action_danger = False
    action_conf   = 0.0
    annotated     = frame.copy()
    gray          = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    results     = yolo_model(frame, verbose=False)
    person_data = []
    danger_data = []

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label  = yolo_model.names[cls_id]
        conf   = float(box.conf[0])
        x1,y1,x2,y2 = map(int, box.xyxy[0])
        if label == "person" and conf > 0.30:
            person_data.append((x1,y1,x2,y2,conf))
        elif label in DANGER_OBJECTS and conf > 0.25:
            danger_data.append((x1,y1,x2,y2,label,conf))

    # Action classification — only 2+ people
    if len(person_data) >= 2:
        raw_danger, raw_conf = classify_action(frame)
        action_history.append(raw_danger)
        danger_votes  = sum(1 for x in action_history if x)
        action_danger = danger_votes >= len(action_history) * 0.5
        action_conf   = raw_conf

    # Draw danger objects
    for (dx1,dy1,dx2,dy2,dlabel,dconf) in danger_data:
        cv2.rectangle(annotated,(dx1,dy1),(dx2,dy2),(0,0,255),3)
        draw_text(annotated, f"DANGER:{dlabel.upper()} {int(dconf*100)}%",
                  (dx1,dy1-8), 0.6, (255,255,255), 2, (0,0,200))

    person_near_risk = []

    for idx,(x1,y1,x2,y2,conf) in enumerate(person_data):
        person_count += 1
        person_h      = y2 - y1
        person_roi    = frame[max(0,y1):y2, max(0,x1):x2]
        person_gray   = gray[max(0,y1):y2, max(0,x1):x2]
        gender        = "Unknown"
        gender_conf   = 0.5
        max_prox_risk = 0
        prox_label    = ""

        for (dx1,dy1,dx2,dy2,dlabel,_) in danger_data:
            dist  = get_distance_px((x1,y1,x2,y2),(dx1,dy1,dx2,dy2))
            prisk, plabel = get_proximity_risk(dist, person_h)
            if prisk > max_prox_risk:
                max_prox_risk = prisk
                prox_label    = f"{dlabel} {plabel}"
            lc  = (0,0,255) if prisk>30 else (0,165,255) if prisk>15 else (0,255,255)
            pcx,pcy = (x1+x2)//2,(y1+y2)//2
            dcx,dcy = (dx1+dx2)//2,(dy1+dy2)//2
            cv2.line(annotated,(pcx,pcy),(dcx,dcy),lc,2)
            mx,my = (pcx+dcx)//2,(pcy+dcy)//2
            draw_text(annotated,f"{int(dist)}px",(mx,my),0.4,lc,1)

        person_near_risk.append((max_prox_risk, prox_label))

        if person_roi.size > 0 and person_roi.shape[0] > 40:
            faces = face_cascade.detectMultiScale(person_gray, 1.1, 5, minSize=(30,30))
            if len(faces) > 0:
                fx,fy,fw,fh = max(faces, key=lambda f: f[2]*f[3])
                face_roi = person_roi[fy:fy+fh, fx:fx+fw]
                if face_roi.size > 0:
                    raw_g, gender_conf = detect_gender(face_roi)
                    gender = smooth_gender(idx, raw_g)
                    fcx = x1+fx+fw//2; fcy = y1+fy+fh//2
                    fc  = (255,105,180) if gender=="Female" else (0,200,255)
                    cv2.circle(annotated,(fcx,fcy),max(fw,fh)//2,fc,2)
                    draw_text(annotated, f"{int(gender_conf*100)}%",
                              (fcx-10, fcy+max(fw,fh)//2+14), 0.38, fc, 1)
            else:
                upper = person_roi[:person_roi.shape[0]//2]
                if upper.size > 0:
                    raw_g, gender_conf = detect_gender(upper)
                    gender = smooth_gender(idx, raw_g)

        if gender == "Female":
            female_count += 1
            box_color = (255,105,180)
        elif gender == "Male":
            male_count += 1
            box_color = (0,200,255)
        else:
            box_color = (0,255,0)

        cv2.rectangle(annotated,(x1,y1),(x2,y2),box_color,3)
        label_txt = f"{gender} {int(gender_conf*100)}%"
        if max_prox_risk >= 20:
            label_txt += f" | WEAPON {prox_label.split()[-1] if prox_label else ''}"
        draw_text(annotated, label_txt, (x1+4,y1-8), 0.55, (0,0,0), 2, box_color)

    # ════════════════════════════
    # RISK ENGINE (Less Sensitive)
    # ════════════════════════════
    hour          = datetime.datetime.now().hour
    is_night      = hour >= 21 or hour <= 5
    is_late_night = hour >= 23 or hour <= 4

    # 1. Violence action (threshold raised to 65%, needs 50% frame agreement)
    if action_danger and female_count >= 1:
        risk += 40
        details.append(f"Dangerous interaction detected ({int(action_conf*100)}% confidence)")
    elif action_danger:
        risk += 20
        details.append(f"Suspicious activity detected ({int(action_conf*100)}% confidence)")

    # 2. Gender ratio
    if female_count >= 1 and male_count >= 5:
        risk += 50
        details.append(f"Woman surrounded by {male_count} men -- extreme danger!")
    elif female_count >= 1 and male_count >= 3:
        risk += 35
        details.append(f"Woman with {male_count} men -- high risk")
    elif female_count >= 1 and male_count == 2:
        risk += 20
        details.append("Woman with 2 men -- monitoring")
    elif female_count >= 1 and male_count == 1:
        risk += 8
        details.append("Woman with 1 man -- low risk")

    # 3. Woman alone
    if female_count >= 1 and male_count == 0 and person_count == 1:
        if is_late_night:
            risk += 30
            details.append("Woman alone -- late night -- elevated risk")
        elif is_night:
            risk += 20
            details.append("Woman alone at night")
        else:
            risk += 5
            details.append("Woman alone -- monitoring")

    # 4. Weapon proximity (reduced weights)
    max_w_risk = max([r for r,_ in person_near_risk], default=0)
    if max_w_risk > 0:
        risk += max_w_risk
        if max_w_risk >= 40:
            details.append("Weapon extremely close to person!")
        elif max_w_risk >= 30:
            details.append("Weapon close to person -- caution")
        elif max_w_risk >= 20:
            details.append("Weapon nearby -- monitoring")
        elif max_w_risk >= 10:
            details.append("Weapon visible in scene")

    # 5. Night time (reduced)
    if is_late_night:
        risk += 15
        if not any("late night" in d.lower() for d in details):
            details.append("Late night hours -- heightened alert")
    elif is_night:
        risk += 8
        if not any("night" in d.lower() for d in details):
            details.append("Night time -- slight risk increase")

    # 6. Large group
    if person_count >= 6 and female_count == 0:
        risk += 10
        details.append(f"Large group: {person_count} people")

    risk = min(risk, 100)

    if risk >= 70:
        label_out, sc = "DANGER",  (0,0,255)
    elif risk >= 40:
        label_out, sc = "WARNING", (0,165,255)
    else:
        label_out, sc = "SAFE",    (0,255,0)

    cv2.rectangle(annotated,(0,0),(frame.shape[1],60),(10,10,10),-1)
    gm = "Custom" if USE_CUSTOM_GENDER else "Caffe" if USE_CAFFE else "Rule"
    status = f"F:{female_count} M:{male_count} Action:{'ALERT' if action_danger else 'OK'} Risk:{risk}% | {label_out} [GM:{gm}]"
    cv2.putText(annotated, status, (8,38), cv2.FONT_HERSHEY_SIMPLEX, 0.58, sc, 2)
    if is_night:
        cv2.putText(annotated, "NIGHT MODE", (frame.shape[1]-155,38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0,165,255), 2)

    return {
        "risk": risk, "label": label_out, "details": details,
        "persons": person_count, "female": female_count,
        "male": male_count, "terrified": 0,
        "action_danger": action_danger,
        "action_conf": round(action_conf*100, 1),
        "frame": annotated, "hour": hour, "is_night": is_night
    }
