# Caspar in a container: the CUDA tests, and the generated solver on Bundle Adjustment in the Large.
# Build and run from the root of the repository:
#   docker build -f symforce/caspar/examples/docker/Dockerfile -t caspar .
#   docker run --rm --init --gpus all caspar                                   # tests and Trafalgar-257
#   docker run --rm --init --gpus all -v caspar-data:/data caspar python3 docker/run_bal.py venice-1778
# --build-arg PRECISION=double builds the solver in double precision.
# CUDA_ARCHS is the compute capability of the GPU: 75 (Turing), 80 or 86 (Ampere), 89 (Ada).
FROM nvidia/cuda:12.4.1-base-ubuntu22.04
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake git libeigen3-dev python3-dev python3-pip \
      cuda-nvcc-12-4 cuda-cccl-12-4 cuda-cudart-dev-12-4 \
    && rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
# The wheel supplies the compiled parts (symengine, cc_sym); the Python code comes from this checkout.
RUN pip3 install --no-cache-dir symforce==0.12.0 numpy==1.26.4 pybind11==2.13.6
ARG JOBS=2
RUN git clone --depth 1 -b v3.7.1 https://github.com/catchorg/Catch2.git /tmp/catch2 \
    && cmake -S /tmp/catch2 -B /tmp/catch2/build -DBUILD_TESTING=OFF \
    && cmake --build /tmp/catch2/build -j"$JOBS" --target install && rm -rf /tmp/catch2

WORKDIR /opt/symforce
COPY .clang-format ruff.toml ./
COPY symforce symforce
COPY test test
ENV PYTHONPATH=/opt/symforce
ARG CUDA_ARCHS=75
RUN cmake -S symforce/caspar/examples/docker/cuda_tests -B /opt/caspar_tests \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
    && cmake --build /opt/caspar_tests -j"$JOBS"

WORKDIR /opt/symforce/symforce/caspar/examples
# PRECISION=double generates the solver in double precision, in this copy of bal_deployed/generate.py
ARG PRECISION=float
ENV CASPAR_PRECISION=$PRECISION
RUN if [ "$PRECISION" = double ]; then sed -i \
      -e 's/CasparLibrary()/CasparLibrary(dtype=mem.DType.DOUBLE)/' \
      -e 's/^symforce.set_epsilon_to_number(.*/symforce.set_epsilon_to_number(1e-15)/' \
      bal_deployed/generate.py && grep -q DType.DOUBLE bal_deployed/generate.py; fi \
    && python3 bal_deployed/generate.py \
    && cmake -S bal_deployed/generated -B /tmp/bal -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" -DCMAKE_PREFIX_PATH="$(python3 -m pybind11 --cmakedir)" \
    && cmake --build /tmp/bal -j"$JOBS" && rm -rf /tmp/bal

RUN useradd -m caspar && mkdir /data && chown caspar /data
USER caspar
CMD ["bash", "docker/run_demo.sh"]
