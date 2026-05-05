import requests

API_KEY = "AIzaSyA5WlzE8qif1X_NQk3anFra8_xHJJK_Wa0"
url = f"https://generativelanguage.googleapis.com/v1beta/models?key={API_KEY}"
response = requests.get(url)

for model in response.json().get("models", []):
    if "generateContent" in model.get("supportedGenerationMethods", []):
        print(model["name"])