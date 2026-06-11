import requests

FAST2SMS_API_KEY = "q1ciwHxAQJkNdX9bunLhTSVsKzlGgEOjamoI4M7FfvrBUy32tRSXrwPRkE4I2hvyx8gFuzMUDZlQK0Ne"
TO_NUMBER = "8789627149"

def send_sms_alert(risk_score, details):
    try:
        detail_text = ", ".join(details) if details else "Multiple risk factors"
        response = requests.post(
            "https://www.fast2sms.com/dev/bulkV2",
            headers={"authorization": FAST2SMS_API_KEY},
            json={
                "route": "q",
                "message": f"WOMEN SAFETY ALERT! Risk:{risk_score}%. {detail_text}",
                "language": "english",
                "flash": 0,
                "numbers": TO_NUMBER
            }
        )
        print(f"SMS: {response.json()}")
    except Exception as e:
        print(f"SMS error: {e}")