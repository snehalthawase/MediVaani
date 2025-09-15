from flask import Flask, render_template, request
import cv2
import numpy as np
from PIL import Image
import pytesseract
import requests
import json
import os
import re

# NOTE: You must have pytesseract installed and configured
# If you haven't already, please install it:
# pip install pytesseract
# You may also need to install the Tesseract OCR engine itself,
# which is an external dependency.

# A placeholder function for image preprocessing.
def preprocess_image(img):
    """
    Applies grayscale conversion to the image for better OCR results.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray

# A placeholder function for text formatting.
def format_text(text):
    """
    Strips leading/trailing whitespace from the text.
    """
    return text.strip()

app = Flask(__name__)

# This is a good place to define your n8n webhook URL.
# It's better to store this as an environment variable in a real application.
N8N_WEBHOOK_URL = "https://snehalthawase14.app.n8n.cloud/webhook-test/OpenAi"

@app.route("/", methods=["GET", "POST"])
def upload_file():
    """
    Handles the image upload, OCR processing, and page rendering.
    """
    raw_text = None
    formatted_text = None
    explanation = None  # We will now pass this to the template
    error_message = None

    if request.method == "POST":
        try:
            if "file" not in request.files or request.files["file"].filename == "":
                error_message = "No file part in the request or no selected file."
            else:
                file = request.files["file"]
                language_input = request.form.get("language", "").lower()

                # Read image
                image = Image.open(file.stream)
                img_np = np.array(image)
                img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

                # Preprocess + OCR
                processed_img = preprocess_image(img_cv)
                # Use default English for Tesseract to avoid errors
                raw_text = pytesseract.image_to_string(processed_img)

                # Filter out unwanted text and clean it up
                cleaned_text = re.sub(r'Result Translation from Hebrew REPORT.*', '', raw_text, flags=re.DOTALL)
                cleaned_text = re.sub(r'[^a-zA-Z0-9\s.]', '', cleaned_text)
                cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()

                formatted_text = format_text(cleaned_text)

                print("Selected language:", language_input)

                # Now, call the n8n API with the cleaned text and the desired language for the LLM
                n8n_response = call_n8n_llm_api(formatted_text, language_input)

                # Extract the explanation from the n8n response
                if isinstance(n8n_response, dict) and "explanation" in n8n_response:
                    explanation = n8n_response["explanation"]
                else:
                    explanation = "Failed to get a simplified explanation from the API."

        except Exception as e:
            error_message = str(e)
            print(f"An error occurred: {error_message}")

    return render_template(
        "index.html",
        raw_text=raw_text,
        formatted_text=formatted_text,
        explanation=explanation,  # Pass the correct variable to the template
        error_message=error_message
    )

def call_n8n_llm_api(text, language="en"):
    """
    Calls the n8n webhook with the processed text and handles potential errors.
    """
    if not N8N_WEBHOOK_URL or N8N_WEBHOOK_URL == "YOUR_N8N_WEBHOOK_URL_HERE":
        print("Webhook URL is not configured. Please set N8N_WEBHOOK_URL.")
        return {"error": "Webhook URL is not configured."}

    payload = {"text": text, "language": language}
    try:
        response = requests.post(N8N_WEBHOOK_URL, json=payload, timeout=10)
        response.raise_for_status()
        return {"explanation": response.text}
    except requests.exceptions.RequestException as e:
        print(f"Error calling n8n webhook: {e}")
        return {"error": f"n8n failed: {e}"}
    except json.JSONDecodeError:
        print("Failed to decode JSON from n8n response.")
        return {"error": "n8n returned a non-JSON response."}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
