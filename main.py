# main.py
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os
from pathlib import Path

HF_MODEL_DIR = "nlp_model"
BASE_DIR = Path(__file__).resolve().parent.parent


app = FastAPI()

class MessageIn(BaseModel):
    text: str

class MessageOut(BaseModel):
    classification: str
    confidence: float
    margin: float
    full_classification_results: list

print("Cargando modelo de clasificación...")

MODEL_PATH = os.path.join(BASE_DIR, 'message-analyzer-nlp', 'nlp_model')

# Carga el tokenizador y el modelo
try:
   tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
   model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
   print("Modelo cargado exitosamente.")
except Exception as e:
   print(f"Error cargando el modelo: {e}")
   tokenizer = None
   model = None

@app.post("/analyze", response_model=MessageOut)
def analyze(msg: MessageIn):
   if model is None or tokenizer is None:
       return {"error": "El modelo no está disponible."}

   # Desactivamos el cálculo de gradientes para acelerar la inferencia
   with torch.no_grad():
       # Tokenizar el texto de entrada
       inputs = tokenizer(msg.text, return_tensors="pt", truncation=True, padding=True, max_length=128)

       # Realizar la predicción
       outputs = model(**inputs)
       logits = outputs.logits

       # Aplicar Softmax para obtener probabilidades
       scores = torch.softmax(logits, dim=-1).squeeze().tolist()

   # Mapear scores a etiquetas y ordenar
   id2label = model.config.id2label
   resultados = sorted(
       [{'label': id2label[i], 'score': score} for i, score in enumerate(scores)],
       key=lambda x: x['score'],
       reverse=True
   )

   # Extraer el top 1 y calcular el margen con el top 2
   top_prediction = resultados[0]
   margin = top_prediction['score'] - resultados[1]['score'] if len(resultados) > 1 else top_prediction['score']

   return {
       "classification": top_prediction['label'],
       "confidence": round(top_prediction['score'], 4),
       "margin": margin,
       "full_classification_results": resultados
   }
