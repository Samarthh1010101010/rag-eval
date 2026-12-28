FROM python:3.13-slim
WORKDIR /srv
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY src src
COPY app app
COPY sample sample
RUN useradd -m app && mkdir data && chown -R app /srv
USER app
EXPOSE 8000
CMD ["uvicorn", "app.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
