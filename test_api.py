import requests

url = "http://127.0.0.1:5000/predict"

student = {
    "aptitude": 80,
    "technical": 85,
    "communication": 75,
    "projects": 3
}

response = requests.post(url, json=student)

print(response.json())