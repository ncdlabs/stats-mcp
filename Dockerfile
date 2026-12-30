FROM python:3.15-alpine
# Runtime is stdlib-only (pyproject dependencies = []); nothing imports
# setuptools or pip. Scanners flag setuptools 70.3.0 (CVE-2025-47273,
# CVE-2026-59890, GHSA-xmj3-9gf7-h52w) from pip's vendored SBOM
# (pip/_vendor/bom.cdx.json: setuptools stripped to pkg_resources), so
# removing setuptools alone is not enough: remove pip and the ensurepip
# bundle too, and fail the build if either is still importable.
RUN python3 -m pip uninstall -y setuptools wheel pip \
 && rm -rf /usr/local/lib/python*/ensurepip \
 && python3 -c "import importlib.util, sys; sys.exit(any(importlib.util.find_spec(m) is not None for m in ('setuptools', 'pip')))"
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
