FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn httpx presidio-analyzer spacy \
 && python -m spacy download xx_ent_wiki_sm
COPY gateway.py .
CMD ["uvicorn", "gateway:app", "--host", "0.0.0.0", "--port", "8000"]
