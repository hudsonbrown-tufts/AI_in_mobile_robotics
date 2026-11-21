# The route guide's container on the UNO Q (built on the board by deploy_guide.py).
# Only the Python packages live in the image; the code is mounted from
# ~/route_guide/app (so a code update is just a restart) and the walks and
# models from ~/route_guide/data (so they survive rebuilds).
FROM python:3.13-slim
RUN pip install --no-cache-dir numpy paho-mqtt
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=2 \
    ROUTE_GUIDE_ON_BOARD=1 \
    ROUTE_GUIDE_DATA=/data
WORKDIR /app
CMD ["python", "server.py"]
