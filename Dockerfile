FROM python:3.13-alpine
WORKDIR /app
# Every module server.py imports must be in the image; copying *.py
# keeps a new tool module from silently breaking container startup.
COPY *.py ./
USER nobody
EXPOSE 8080
# Bind all interfaces inside the container so the published port is
# reachable. Authentication is still required: pass STATS_MCP_TOKEN
# (or mount STATS_MCP_TOKENS_FILE), or explicitly opt out with
# STATS_MCP_ALLOW_UNAUTHENTICATED=1 on a trusted network only.
ENV STATS_MCP_HOST=0.0.0.0 PORT=8080 PYTHONUNBUFFERED=1
HEALTHCHECK --interval=30s --timeout=3s \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz')"
CMD ["python3", "server.py"]
