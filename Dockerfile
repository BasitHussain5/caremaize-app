FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}"]
RUN python -c "import urllib.request,os; os.makedirs('model',exist_ok=True); urllib.request.urlretrieve('https://github.com/BasitHussain5/caremaize-app/releases/download/v1/resnet18.onnx','model/resnet18.onnx')"
