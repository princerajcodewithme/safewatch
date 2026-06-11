from flask import Flask, Response, jsonify
from flask_cors import CORS
import cv2
import time
from detector import analyze_frame
from alert import send_sms_alert

app = Flask(__name__)
CORS(app)

latest_result = {
    "risk": 0, "label": "SAFE",
    "details": [], "persons": 0,
    "female": 0, "male": 0
}
alert_sent = False

def generate():
    global latest_result, alert_sent
    camera = cv2.VideoCapture(0)
    frame_count = 0

    while True:
        ret, frame = camera.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame_count += 1
        if frame_count % 2 == 0:
            try:
                result = analyze_frame(frame)
                latest_result = result
                if result["risk"] >= 70 and not alert_sent:
                    send_sms_alert(result["risk"], result["details"])
                    alert_sent = True
                if result["risk"] < 40:
                    alert_sent = False
                out = result.get("frame", frame)
            except Exception as e:
                print(f"Error: {e}")
                out = frame
        else:
            out = frame

        _, buffer = cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n'
               + buffer.tobytes() + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/result')
def result():
    try:
        safe_result = {
            "risk": int(latest_result.get("risk", 0)),
            "label": str(latest_result.get("label", "SAFE")),
            "details": list(latest_result.get("details", [])),
            "persons": int(latest_result.get("persons", 0)),
            "female": int(latest_result.get("female", 0)),
            "male": int(latest_result.get("male", 0)),
            "terrified": int(latest_result.get("terrified", 0)),
            "hour": int(latest_result.get("hour", 0)),
        }
        return jsonify(safe_result)
    except Exception as e:
        print(f"Result error: {e}")
        return jsonify({
            "risk": 0, "label": "SAFE",
            "details": [], "persons": 0,
            "female": 0, "male": 0,
            "terrified": 0, "hour": 0
        })

@app.route('/start')
def start():
    return jsonify({"status": "running"})

if __name__ == '__main__':
    print("✅ SafeWatch starting on port 5001...")
    app.run(port=5001, debug=False, threaded=True)