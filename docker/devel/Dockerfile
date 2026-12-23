ARG CANN_VERSION=9.3.0-beta.2
ARG NPU_TYPE=910b
ARG OS_TYPE=openeuler24.03
ARG BASE_PY_VERSION=3.12
ARG TORCH_VERSION=2.12.0
ARG TORCHVISION_VERSION=0.27.0
ARG TORCH_NPU_VERSION=2.12.0
ARG PY_VERSION=3.12
ARG CONDA_ENV_NAME=torch2.12
ARG DRIVINGSDK_BRANCH=26.3.0
ARG SETUPTOOLS_VERSION=76.0.0

# ============================================================================
# Stage 1: Base Environment
# ============================================================================
FROM swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:${CANN_VERSION}-${NPU_TYPE}-${OS_TYPE}-py${BASE_PY_VERSION} AS base

ARG OS_TYPE

# Install system dependencies based on OS type
RUN if [ "${OS_TYPE}" = "ubuntu22.04" ]; then \
        apt-get update && apt-get install -y \
            gcc g++ make cmake \
            git wget curl vim \
            protobuf-compiler libprotobuf-dev \
            net-tools && \
            apt-get clean && rm -rf /var/lib/apt/lists/*; \
    else \
        yum install -y \
            gcc gcc-c++ make cmake \
            git wget curl vim \
            protobuf protobuf-devel \
            net-tools && \
            yum clean all; \
    fi

# ============================================================================
# Stage 2: Install Miniconda
# ============================================================================
FROM base AS env-builder

# Install Miniconda
RUN ARCH=$(uname -m) && \
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-${ARCH}.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p /opt/conda && \
    rm /tmp/miniconda.sh

ENV PATH=/opt/conda/bin:$PATH

RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# ============================================================================
# Stage 3: Builder - Create conda env with PyTorch + torch-npu + deps
# ============================================================================
FROM env-builder AS builder

ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCH_NPU_VERSION
ARG PY_VERSION
ARG CONDA_ENV_NAME
ARG SETUPTOOLS_VERSION

# Copy requirements file for better layer caching
COPY requirements.txt /tmp/requirements.txt

# Create conda environment
RUN conda create -n ${CONDA_ENV_NAME} python=${PY_VERSION} -y && \
    conda clean -ay && \
    # Create fixed symlink for VS Code interpreter path
    ln -sf /opt/conda/envs/${CONDA_ENV_NAME} /opt/conda/envs/default

# Configure pip mirror for the env
RUN printf '%s\n' \
    '[global]' \
    'index-url = https://mirrors.huaweicloud.com/repository/pypi/simple/' \
    'timeout = 120' \
    'retries = 10' \
    '' \
    '[install]' \
    'trusted-host = mirrors.huaweicloud.com' \
    'resume-retries = 30' \
    > /opt/conda/envs/${CONDA_ENV_NAME}/pip.conf

# Install PyTorch CPU, torch-npu, and project dependencies
RUN source /opt/conda/etc/profile.d/conda.sh && \
    conda activate ${CONDA_ENV_NAME} && \
    /opt/conda/envs/${CONDA_ENV_NAME}/bin/pip install --no-cache-dir --upgrade pip setuptools==${SETUPTOOLS_VERSION} wheel

RUN /opt/conda/envs/${CONDA_ENV_NAME}/bin/pip install --no-cache-dir --no-deps \
    torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} \
    --index-url https://download.pytorch.org/whl/cpu

RUN /opt/conda/envs/${CONDA_ENV_NAME}/bin/pip install --no-cache-dir \
    filelock "typing-extensions>=4.10.0" "sympy>=1.13.3" networkx jinja2 "fsspec>=0.8.5" numpy pillow mpmath MarkupSafe

RUN /opt/conda/envs/${CONDA_ENV_NAME}/bin/pip install --no-cache-dir torch-npu==${TORCH_NPU_VERSION}

RUN /opt/conda/envs/${CONDA_ENV_NAME}/bin/pip install --no-cache-dir -r /tmp/requirements.txt

# ============================================================================
# Stage 4: Dev - Compile and install DrivingSDK 26.3.0 branch
# ============================================================================
FROM builder AS dev

ARG NPU_TYPE
ARG PY_VERSION
ARG CONDA_ENV_NAME
ARG DRIVINGSDK_BRANCH

# Clone the DrivingSDK 26.3.0 branch and compile from source
RUN source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    source /opt/conda/etc/profile.d/conda.sh && \
    conda activate ${CONDA_ENV_NAME} && \
    cd /tmp && \
    git clone -b ${DRIVINGSDK_BRANCH} https://gitcode.com/Ascend/DrivingSDK.git && \
    cd DrivingSDK && \
    BUILD_A5=""; \
    if [ "${NPU_TYPE}" = "950" ]; then BUILD_A5="--a5"; fi; \
    bash ci/build.sh ${BUILD_A5} --python=${PY_VERSION} && \
    /opt/conda/envs/${CONDA_ENV_NAME}/bin/pip install --force-reinstall --no-deps dist/*.whl && \
    cd / && \
    rm -rf /tmp/DrivingSDK

# Shell configuration: conda init + auto-activate env + CANN env
ENV CONDA_ENV_NAME=${CONDA_ENV_NAME}

RUN echo "source /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc && \
    echo "conda activate ${CONDA_ENV_NAME}" >> ~/.bashrc && \
    echo "source /usr/local/Ascend/ascend-toolkit/set_env.sh" >> ~/.bashrc

WORKDIR /workspace/DrivingSDK_op
