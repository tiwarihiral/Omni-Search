FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json ./
RUN npm install
COPY frontend/ ./
RUN npx vite build

FROM python:3.12-slim
WORKDIR /app/backend
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/ ./
COPY sample_data/ /app/sample_data/
COPY --from=web /web/dist /app/frontend/dist
ENV OMNI_DATA_DIR=/data HF_HOME=/models
EXPOSE 8000
CMD ["uvicorn", "omnisearch.api:app", "--host", "0.0.0.0", "--port", "8000"]
