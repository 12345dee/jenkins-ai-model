FROM python:3.11-slim
WORKDIR /app

# Install deps for API
COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code
COPY api/app.py /app/app.py

# Model artifact (produced by training step)
RUN mkdir -p /app/model
COPY artifacts/model.joblib /app/model/model.joblib

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
