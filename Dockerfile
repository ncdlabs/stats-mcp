FROM python:3.15-alpine
# Runtime is stdlib-only (pyproject dependencies = []); nothing imports
# setuptools. The base image's bundled setuptools 70.3.0 carries
# CVE-2025-47273, CVE-2026-59890 and GHSA-xmj3-9gf7-h52w, so remove it
# (pip stays, so optional extras can still be installed if wanted) and
# fail the build if it is still importable afterwards.
RUN python3 -m pip uninstall -y setuptools \
 && rm -f /usr/local/lib/python*/ensurepip/_bundled/setuptools*.whl \
 && python3 -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('setuptools') is not None)"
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
