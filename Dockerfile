FROM python:3.11-bookworm
WORKDIR /app
RUN apt-get update && apt-get install -y libsqlite3-0 sqlite3 && ldconfig && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "import sqlite3; print(sqlite3.sqlite_version)"
COPY . .
EXPOSE 8080
CMD ["python", "main.py"]
