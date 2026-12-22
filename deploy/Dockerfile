FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn pydantic pyyaml numpy scipy
COPY app/ /app/app/

EXPOSE 8000
CMD ["uvicorn", "app.ags_servicio_multiagente_v3:app", "--host", "0.0.0.0", "--port", "8000"]
