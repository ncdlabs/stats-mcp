FROM python:3.13-alpine
WORKDIR /app
COPY core.py algebra.py board.py compare.py dates.py units.py physics.py physics_em.py quantum_astro.py advanced.py compsci.py server.py ./
USER nobody
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz')"
CMD ["python3", "server.py"]
