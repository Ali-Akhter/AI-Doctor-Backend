from rest_framework.decorators import api_view
from rest_framework.response import Response
import joblib
import numpy as np
import requests
import os
from dotenv import load_dotenv

load_dotenv()
model = joblib.load("my_app/ml_models/knn_model.pkl")
scaler = joblib.load("my_app/ml_models/scaler.pkl")
label_encoder = joblib.load("my_app/ml_models/label_encoder.pkl")
symptom_model = joblib.load("my_app/ml_models/naive_bayes_disease_model.pkl")
symptom_columns = joblib.load("my_app/ml_models/symptom_columns.pkl")
thyroid_model = joblib.load("my_app/ml_models/thyroid_model.pkl")
thyroid_encoder = joblib.load("my_app/ml_models/thyroid_label_encoder.pkl")

API_KEY = os.getenv("API_KEY")
@api_view(['POST'])
def predict_api(request):
    data = request.data

    values = [
        float(data['WBC']),
        float(data['LYMp']),
        float(data['NEUTp']),
        float(data['LYMn']),
        float(data['NEUTn']),
        float(data['RBC']),
        float(data['HGB']),
        float(data['HCT']),
        float(data['MCV']),
        float(data['MCH']),
        float(data['MCHC']),
        float(data['PLT']),
        float(data['PDW']),
        float(data['PCT']),
    ]

    input_array = np.array(values).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)
    result = label_encoder.inverse_transform(prediction)[0]

    # ---------------- AI PART ----------------

    prompt = f"""
You are a medical assistant.

Disease: {result}

Explain in simple words:
1. What is this disease?
2. Symptoms
3. Precautions
4. Risk level (mild, moderate, severe)

Keep it short and easy to understand for normal people.
"""

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
                "Accept": "application/json"
            },
            json={
                "model": "openai/gpt-4o-mini",
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 300
            }
        )

        print(response.status_code)
        print(response.text)

        ai_report = response.json()["choices"][0]["message"]["content"]
        ai_report = ai_report.replace("###", "")
        ai_report = ai_report.replace("**", "")

    except Exception as e:
        print("AI ERROR:", e)
        ai_report = "AI explanation not available."

    # ---------------- FINAL RESPONSE ----------------
    return Response({
        "result": result,
        "ai_report": ai_report
    })

@api_view(['POST'])
def symptom_predict_api(request):
    text = request.data.get("text", "").lower()

    # Step 1: create empty vector (230 symptoms)
    features = [0] * len(symptom_columns)

    # Step 2: map symptoms from text
    for i, symptom in enumerate(symptom_columns):
        if symptom in text:
            features[i] = 1

    # Step 3: ML prediction
    input_array = np.array(features).reshape(1, -1)
    prediction = symptom_model.predict(input_array)
    result = prediction[0]

    # ---------------- AI PART (SAME AS BLOOD API) ----------------

    prompt = f"""
You are a medical assistant.

Disease: {result}

Return response in STRICT FORMAT make paragraph of each format:

1. WHAT IS IT:
Explain disease in 4-5 lines.

2. SYMPTOMS:
Give bullet points.

3. PRECAUTIONS:
Give bullet points.

4. RISK LEVEL:
(mild / moderate / severe) and short explanation.

Rules:
- Keep it clean
- Use headings exactly as above
- Do not write everything in one paragraph
"""

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
                "Accept": "application/json"
            },
            json={
                "model": "openai/gpt-4o-mini",
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 300
            }
        )

        ai_report = response.json()["choices"][0]["message"]["content"]

        # cleanup
        ai_report = ai_report.replace("###", "")
        ai_report = ai_report.replace("**", "")

    except Exception as e:
        print("AI ERROR:", e)
        ai_report = "AI explanation not available."

    # ---------------- FINAL RESPONSE ----------------
    return Response({
        "result": result,
        "ai_report": ai_report
    })

@api_view(['POST'])
def thyroid_predict_api(request):

    data = request.data

    def num(value):
        if value in [None, "", "null"]:
            return np.nan
        return float(value)

    values = [
        num(data.get("age")),
        1 if data.get("sex") == "M" else 0,

        int(data.get("on_thyroxine", 0)),
        int(data.get("query_on_thyroxine", 0)),
        int(data.get("on_antithyroid_medication", 0)),
        int(data.get("sick", 0)),
        int(data.get("pregnant", 0)),
        int(data.get("thyroid_surgery", 0)),
        int(data.get("i131_treatment", 0)),
        int(data.get("query_hypothyroid", 0)),
        int(data.get("query_hyperthyroid", 0)),
        int(data.get("lithium", 0)),
        int(data.get("goitre", 0)),
        int(data.get("tumor", 0)),
        int(data.get("hypopituitary", 0)),
        int(data.get("psych", 0)),

        num(data.get("TSH")),
        num(data.get("T3")),
        num(data.get("TT4")),
        num(data.get("T4U")),
        num(data.get("FTI"))
    ]

    prediction = thyroid_model.predict([values])
    result = thyroid_encoder.inverse_transform(prediction)[0]

    # ---------------- AI ONLY IF NOT NEGATIVE ----------------
    ai_report = None   # default no AI call

    if result.lower() != "negative":

        prompt = f"""
You are a medical assistant.

Disease: {result}

Explain in simple words:
1. What is this disease?
2. Symptoms
3. Precautions
4. Risk level (mild, moderate, severe)

Keep it short and easy to understand.
"""

        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                    "Accept": "application/json"
                },
                json={
                    "model": "openai/gpt-4o-mini",
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "max_tokens": 300
                }
            )

            ai_report = response.json()["choices"][0]["message"]["content"]
            ai_report = ai_report.replace("###", "").replace("**", "")

        except Exception as e:
            print("AI ERROR:", e)
            ai_report = "AI explanation not available."

    # ---------------- FINAL RESPONSE ----------------
    return Response({
        "result": result,
        "ai_report": ai_report
    })