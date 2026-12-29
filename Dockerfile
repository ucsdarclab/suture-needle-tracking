# Suture needle tracking (Chiu et al., IROS 2022), CPU only.
# The repository has no licence file: build the image locally, do not publish it.
#
#   docker build -t suture-needle:demo .
#   mkdir -p data out && chmod 777 data out
#   docker run --rm --init -v "$PWD/data:/opt/app/data" suture-needle:demo bash docker/fetch_data.sh
#   docker run --rm --init -v "$PWD/data:/opt/app/data:ro" -v "$PWD/out:/out" suture-needle:demo
FROM python:3.8-slim-bullseye
RUN pip install --no-cache-dir numpy==1.21.6 scipy==1.7.3 pandas==1.3.5 \
        transforms3d==0.4.1 opencv-python-headless==4.5.5.64 gdown==5.2.0 \
 && pip install --no-cache-dir torch==1.8.0+cpu \
        -f https://download.pytorch.org/whl/torch_stable.html
WORKDIR /opt/app
COPY run.sh ./
COPY tracking ./tracking
COPY docker ./docker
RUN useradd -m demo && mkdir -p /out data && chown demo /out data
ENV PYTHONPATH=/opt/app PYTHONUNBUFFERED=1 OUT_DIR=/out OMP_NUM_THREADS=1
USER demo
CMD ["bash", "docker/run_demo.sh"]
