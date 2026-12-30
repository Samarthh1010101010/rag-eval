#!/bin/bash
# Build and (re)start the app behind Caddy, which obtains the HTTPS certificate.
# Run as root on the server. Settings come from /etc/rag-eval.env, written by the
# CloudFormation template: SITE, LLM, DATASET, DAILY_LIMIT, REGION, KEY_PARAMETER.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . /etc/rag-eval.env; set +a

if [ "$LLM" = gemini ]; then
  # read at start and passed through the environment, so the key is never written to disk here
  GEMINI_API_KEY=$(aws ssm get-parameter --region "$REGION" --name "$KEY_PARAMETER" \
    --with-decryption --query Parameter.Value --output text)
  export GEMINI_API_KEY
fi

docker build -t rag-eval .
docker network inspect web >/dev/null 2>&1 || docker network create web
docker rm -f app caddy >/dev/null 2>&1 || true

# no published port: only Caddy can reach the app, so its X-Forwarded-For can be trusted
docker run -d --name app --network web --restart unless-stopped \
  -e LLM -e DATASET -e DAILY_LIMIT -e GEMINI_API_KEY -e FORWARDED_ALLOW_IPS='*' \
  -v rag-state:/srv/state -v rag-data:/srv/data rag-eval

docker run -d --name caddy --network web --restart unless-stopped \
  -p 80:80 -p 443:443 -v caddy-data:/data caddy:2 \
  caddy reverse-proxy --from "$SITE" --to app:8000

for _ in $(seq 60); do
  if docker exec app python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=3)" 2>/dev/null; then
    echo "Running at https://$SITE"
    exit 0
  fi
  sleep 5
done
docker logs --tail 50 app
exit 1
