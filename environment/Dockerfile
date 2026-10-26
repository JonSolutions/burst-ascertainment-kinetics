FROM python:3.13-slim-bookworm
RUN pip install --no-cache-dir numpy==2.3.5 scipy==1.17.0
COPY recover.py /app/recover.py
COPY data/ /app/data/
RUN chmod 755 /app && chmod 644 /app/recover.py
WORKDIR /app
