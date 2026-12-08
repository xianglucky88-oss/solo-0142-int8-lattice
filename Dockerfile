ARG BASE_IMAGE=python:3.11.2-slim-bullseye
FROM $BASE_IMAGE
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY int8lattice int8lattice
COPY scripts scripts
RUN python -c "import sys; assert sys.version_info[:3] == (3, 11, 2)" \
    && python -m compileall -q int8lattice scripts
USER 65534:65534
RUN python -B -m scripts.verify ranking
CMD ["python", "-B", "-m", "scripts.verify"]
