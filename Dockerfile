FROM python:3.10.11-slim

WORKDIR /app

RUN mkdir PIPE
COPY PIPE/FINALPIPE.pkl PIPE/
COPY requirements.txt .
COPY main.py .

RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

EXPOSE 8000

CMD ["uvicorn","main:app","--host","0.0.0.0","--port","8000"]