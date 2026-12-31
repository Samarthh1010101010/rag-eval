FROM node:22-slim AS web
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web .
RUN npm run build

FROM python:3.13-slim
WORKDIR /srv
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY src src
COPY app app
COPY --from=web /build/app/static app/static
COPY sample sample
RUN useradd -m app && mkdir data state && chown -R app /srv
# accounts and the audit log live in state/, mounted as a volume so redeploys keep them
ENV AUDIT_DB=/srv/state/audit.db AUTH_DB=/srv/state/auth.db
USER app
EXPOSE 8000
CMD ["uvicorn", "app.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
