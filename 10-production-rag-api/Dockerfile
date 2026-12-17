FROM python:3.12-slim
WORKDIR /app
# No dependencies to install: the service is pure standard library.
COPY app/ app/
COPY data/ data/
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["python3", "app/server.py", "--port", "8000"]
