FROM python:3.13-slim-bookworm
RUN pip install --no-cache-dir numpy==2.3.5 scipy==1.17.0 pytest==8.4.1 pytest-json-ctrf==0.3.5
RUN mkdir -p /app
RUN mkdir -p /logs/verifier
COPY . /tests/
RUN chmod 700 /tests && chmod -R go-rwx /tests && chmod 755 /app && chmod 700 /logs/verifier
WORKDIR /tests
