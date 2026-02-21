from flask import Flask, render_template, request, jsonify, session
import os
import torch
import joblib
import cv2

# ---------------- ML IMPORTS ----------------
from preprocessing.basic_preprocess import basic_preprocess
from unet.unet_segment import unet_segment
from models.densenet_loader import load_densenet
from inference.predict import predict_diseases

# ---------------- AGENT IMPORTS ----------------
from llm_agents.diagnosis_agent import diagnosis_agent
from llm_agents.validation_agent import validation_agent
from llm_agents.risk_agent import risk_assessment_agent
from llm_agents.explanation_agent import explanation_agent
from llm_agents.report_agent import report_agent

# ---------------- APP INIT ----------------
app = Flask(__name__)
app.secret_key = "eye-ai-secret-key"   # REQUIRED for session
os.makedirs("static", exist_ok=True)

device = torch.device("cpu")

# ---------------- LOAD MODELS ----------------
densenet = load_densenet(device)
lgb_model = joblib.load("models/lightgbm_classifier (1).pkl")

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_image():
    try:
        if "image" not in request.files:
            return jsonify(error="No image received"), 400

        # Clear previous agent results
        session.pop("agent_outputs", None)

        # ---------- SAVE IMAGE ----------
        file = request.files["image"]
        img_path = os.path.join("static", "captured.jpg")
        file.save(img_path)

        # ---------- PREPROCESS ----------
        img = basic_preprocess(img_path)
        img = unet_segment(img)

        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        # ---------- MODEL PREDICTION ----------
        predictions, confidence_scores = predict_diseases(
            densenet, lgb_model, img, return_confidence=True
        )

        # ---------- AGENT PIPELINE ----------
        ml_output = {
            "diseases": predictions,
            "confidence": confidence_scores
        }

       # diag = diagnosis_agent(ml_output)
        #valid = validation_agent(diag)
        #risk = risk_assessment_agent(valid)
        #explain = explanation_agent(valid)
        #reports = report_agent(valid["validated_diagnosis"], risk, explain)

        # ---------- STORE AGENT OUTPUTS ----------
       # session["agent_outputs"] = {
        #    "diagnosis": diag,
         #   "validation": valid,
          #  "risk": risk,
           # "explanation": explain,
            #"report": reports
       # }

        # ✅ IMPORTANT FIX:
        # Send RAW MODEL OUTPUT to frontend (N, D, G, C, A, H, M, O)
        return jsonify({
            "prediction": predictions
        })

    except Exception as e:
        return jsonify(error=str(e)), 500

@app.route("/agent/<agent_name>")
def agent_page(agent_name):
    agent_outputs = session.get("agent_outputs")

    if not agent_outputs or agent_name not in agent_outputs:
        return "Please upload an image first."

    return render_template(
        "agent.html",
        agent_name=agent_name.title(),
        agent_output=agent_outputs[agent_name]
    )

# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)