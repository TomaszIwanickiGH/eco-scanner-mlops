# 1. Używamy oficjalnego, lekkiego obrazu Pythona jako bazy
FROM python:3.11-slim

# 2. Ustawiamy katalog roboczy wewnątrz kontenera
WORKDIR /app

# 3. Tylko szybka aktualizacja systemu
RUN apt-get update && apt-get install -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# 4. Kopiujemy odchudzony plik wymagań
COPY requirements-docker.txt requirements.txt

# 5. Instalujemy lekkie biblioteki wewnątrz kontenera
RUN pip install --no-cache-dir -r requirements.txt

# 6. Kopiujemy kod aplikacji oraz wyeksportowany model ONNX do kontenera
COPY app.py .
COPY garbage_resnet18.onnx .
COPY garbage_resnet18.onnx.data .

# 7. Informujemy, że kontener będzie nasłuchiwał na porcie 8000
EXPOSE 8000

# 8. Polecenie, które uruchomi nasz serwer po starcie kontenera
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]