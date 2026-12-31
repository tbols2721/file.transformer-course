FROM python:3.12-slim
LABEL purpose="day0-cpu-demo"
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
COPY site/index.html /app/index.html
EXPOSE 8000
USER 65534:65534
STOPSIGNAL SIGTERM
CMD ["python", "-m", "http.server", "8000", "--bind", "0.0.0.0"]
