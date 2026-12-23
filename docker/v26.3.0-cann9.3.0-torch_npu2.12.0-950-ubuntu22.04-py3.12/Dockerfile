# ============================================================================
# DrivingSDK 26.3.0 (source: branch 26.3.0) / CANN 9.3.0 / TorchNPU 26.3.0
# (torch_npu 2.12.0)
# Product: Ascend 950
# OS: Ubuntu 22.04
# Python: 3.12
#
# Image tag:
# v26.3.0-cann9.3.0-torch_npu2.12.0-950-ubuntu22.04-py3.12
# ============================================================================

ARG CANN_VERSION=9.3.0-beta.2
ARG NPU_TYPE=950
ARG OS_TYPE=ubuntu22.04
ARG PYTHON_VERSION=3.12
ARG TORCH_VERSION=2.12.0
ARG TORCHVISION_VERSION=0.27.0
ARG TORCH_NPU_VERSION=2.12.0

# Model environments (PyTorch 2.7.1 + TorchNPU 26.2.0)
ARG MODEL_PYTHON_VERSION=3.11
ARG MODEL_TORCH_VERSION=2.7.1
ARG MODEL_TORCHVISION_VERSION=0.22.1
ARG MODEL_TORCHAUDIO_VERSION=2.7.1
ARG MODEL_TORCH_NPU_VERSION=2.7.1.post11

# ============================================================================
# Stage 1: Base Environment
# ============================================================================
FROM swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:${CANN_VERSION}-${NPU_TYPE}-${OS_TYPE}-py${PYTHON_VERSION} AS base

# Install system dependencies based on OS type
RUN apt-get update && apt-get install -y \
    gcc g++ make cmake \
    git wget curl vim \
    protobuf-compiler libprotobuf-dev \
    net-tools && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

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
# Stage 3: Create torch2.12 Environment
# ============================================================================
FROM env-builder AS torch212-env

ARG NPU_TYPE
ARG PYTHON_VERSION
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCH_NPU_VERSION

# Copy requirements file from Driving SDK repository
COPY requirements.txt /tmp/requirements.txt

# Create PyTorch2.12.0 environment
RUN conda create -n torch2.12 python=${PYTHON_VERSION} -y && \
    conda clean -ay

RUN printf '%s\n' \
    '[global]' \
    'index-url = https://mirrors.huaweicloud.com/repository/pypi/simple/' \
    'timeout = 120' \
    'retries = 10' \
    '' \
    '[install]' \
    'trusted-host = mirrors.huaweicloud.com' \
    'resume-retries = 30' \
    > /opt/conda/envs/torch2.12/pip.conf

RUN source /opt/conda/etc/profile.d/conda.sh && \
    conda activate torch2.12 && \
    /opt/conda/envs/torch2.12/bin/pip install --no-cache-dir --upgrade pip setuptools==76.0.0 wheel

RUN /opt/conda/envs/torch2.12/bin/pip install --no-cache-dir --no-deps \
    torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} \
    --index-url https://download.pytorch.org/whl/cpu

RUN /opt/conda/envs/torch2.12/bin/pip install --no-cache-dir \
    filelock "typing-extensions>=4.10.0" "sympy>=1.13.3" networkx jinja2 "fsspec>=0.8.5" numpy pillow mpmath MarkupSafe

RUN /opt/conda/envs/torch2.12/bin/pip install --no-cache-dir torch-npu==${TORCH_NPU_VERSION}

RUN /opt/conda/envs/torch2.12/bin/pip install --no-cache-dir -r /tmp/requirements.txt

# Build DrivingSDK from branch 26.3.0 source for Ascend 950 (A5)
COPY . /opt/DrivingSDK

RUN source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    source /opt/conda/etc/profile.d/conda.sh && \
    conda activate torch2.12 && \
    cd /opt/DrivingSDK && \
    rm -rf build dist && \
    BUILD_WITHOUT_SHA=1 bash ci/build.sh --a5 --python=${PYTHON_VERSION}

RUN /opt/conda/envs/torch2.12/bin/pip install --no-cache-dir --force-reinstall --no-deps \
    /opt/DrivingSDK/dist/*.whl

# ============================================================================
# Stage 4: Create BEVFormer Environment
# ============================================================================
FROM torch212-env AS bevformer-env

ARG NPU_TYPE
ARG MODEL_PYTHON_VERSION
ARG MODEL_TORCH_VERSION
ARG MODEL_TORCHVISION_VERSION
ARG MODEL_TORCHAUDIO_VERSION
ARG MODEL_TORCH_NPU_VERSION

# Copy installation script and model files from Driving SDK repository
COPY docker/install_bevformer.sh /tmp/install_bevformer.sh
COPY model_examples/BEVFormer /tmp/BEVFormer

# Create bevformer environment
RUN conda create -n bevformer python=${MODEL_PYTHON_VERSION} -y && \
    conda clean -ay

RUN printf '%s\n' \
    '[global]' \
    'index-url = https://mirrors.huaweicloud.com/repository/pypi/simple/' \
    'timeout = 120' \
    'retries = 10' \
    '' \
    '[install]' \
    'trusted-host = mirrors.huaweicloud.com' \
    'resume-retries = 30' \
    > /opt/conda/envs/bevformer/pip.conf

RUN source /opt/conda/etc/profile.d/conda.sh && \
    conda activate bevformer && \
    /opt/conda/envs/bevformer/bin/pip install --no-cache-dir --upgrade pip setuptools==76.0.0 wheel

RUN /opt/conda/envs/bevformer/bin/pip install --no-cache-dir --no-deps \
    torch==${MODEL_TORCH_VERSION} torchvision==${MODEL_TORCHVISION_VERSION} torchaudio==${MODEL_TORCHAUDIO_VERSION} \
    --index-url https://download.pytorch.org/whl/cpu

RUN /opt/conda/envs/bevformer/bin/pip install --no-cache-dir \
    filelock "typing-extensions>=4.10.0" "sympy>=1.13.3" networkx jinja2 "fsspec>=0.8.5" numpy pillow mpmath MarkupSafe

RUN /opt/conda/envs/bevformer/bin/pip install --no-cache-dir torch-npu==${MODEL_TORCH_NPU_VERSION}

RUN /opt/conda/envs/bevformer/bin/pip install --no-cache-dir -r /tmp/requirements.txt

# Rebuild DrivingSDK from source for the model environment's Python/PyTorch
RUN source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    source /opt/conda/etc/profile.d/conda.sh && \
    conda activate bevformer && \
    cd /opt/DrivingSDK && \
    rm -rf build dist && \
    BUILD_WITHOUT_SHA=1 bash ci/build.sh --a5 --python=${MODEL_PYTHON_VERSION}

RUN /opt/conda/envs/bevformer/bin/pip install --no-cache-dir --force-reinstall --no-deps \
    /opt/DrivingSDK/dist/*.whl

RUN source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    source /opt/conda/etc/profile.d/conda.sh && \
    conda activate bevformer && \
    bash /tmp/install_bevformer.sh "${NPU_TYPE}"

# ============================================================================
# Stage 5: Create BEVFusion Environment
# ============================================================================
FROM bevformer-env AS bevfusion-env

ARG NPU_TYPE
ARG MODEL_PYTHON_VERSION
ARG MODEL_TORCH_VERSION
ARG MODEL_TORCHVISION_VERSION
ARG MODEL_TORCHAUDIO_VERSION
ARG MODEL_TORCH_NPU_VERSION

# Copy installation script and model files from Driving SDK repository
COPY docker/install_bevfusion.sh /tmp/install_bevfusion.sh
COPY model_examples/BEVFusion /tmp/BEVFusion

# Create bevfusion environment
RUN conda create -n bevfusion python=${MODEL_PYTHON_VERSION} -y && \
    conda clean -ay

RUN printf '%s\n' \
    '[global]' \
    'index-url = https://mirrors.huaweicloud.com/repository/pypi/simple/' \
    'timeout = 120' \
    'retries = 10' \
    '' \
    '[install]' \
    'trusted-host = mirrors.huaweicloud.com' \
    'resume-retries = 30' \
    > /opt/conda/envs/bevfusion/pip.conf

RUN source /opt/conda/etc/profile.d/conda.sh && \
    conda activate bevfusion && \
    /opt/conda/envs/bevfusion/bin/pip install --no-cache-dir --upgrade pip setuptools==76.0.0 wheel

RUN /opt/conda/envs/bevfusion/bin/pip install --no-cache-dir --no-deps \
    torch==${MODEL_TORCH_VERSION} torchvision==${MODEL_TORCHVISION_VERSION} torchaudio==${MODEL_TORCHAUDIO_VERSION} \
    --index-url https://download.pytorch.org/whl/cpu

RUN /opt/conda/envs/bevfusion/bin/pip install --no-cache-dir \
    filelock "typing-extensions>=4.10.0" "sympy>=1.13.3" networkx jinja2 "fsspec>=0.8.5" numpy pillow mpmath MarkupSafe

RUN /opt/conda/envs/bevfusion/bin/pip install --no-cache-dir torch-npu==${MODEL_TORCH_NPU_VERSION}

RUN /opt/conda/envs/bevfusion/bin/pip install --no-cache-dir -r /tmp/requirements.txt

RUN /opt/conda/envs/bevfusion/bin/pip install --no-cache-dir --force-reinstall --no-deps \
    /opt/DrivingSDK/dist/*.whl

RUN source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    source /opt/conda/etc/profile.d/conda.sh && \
    conda activate bevfusion && \
    bash /tmp/install_bevfusion.sh "${NPU_TYPE}"

# ============================================================================
# Stage 6: Create Sparse4D Environment
# ============================================================================
FROM bevfusion-env AS sparse4d-env

ARG NPU_TYPE
ARG MODEL_PYTHON_VERSION
ARG MODEL_TORCH_VERSION
ARG MODEL_TORCHVISION_VERSION
ARG MODEL_TORCHAUDIO_VERSION
ARG MODEL_TORCH_NPU_VERSION

# Copy installation script and model files from Driving SDK repository
COPY docker/install_sparse4d.sh /tmp/install_sparse4d.sh
COPY model_examples/Sparse4D /tmp/Sparse4D

# Create sparse4d environment
RUN conda create -n sparse4d python=${MODEL_PYTHON_VERSION} -y && \
    conda clean -ay

RUN printf '%s\n' \
    '[global]' \
    'index-url = https://mirrors.huaweicloud.com/repository/pypi/simple/' \
    'timeout = 120' \
    'retries = 10' \
    '' \
    '[install]' \
    'trusted-host = mirrors.huaweicloud.com' \
    'resume-retries = 30' \
    > /opt/conda/envs/sparse4d/pip.conf

RUN source /opt/conda/etc/profile.d/conda.sh && \
    conda activate sparse4d && \
    /opt/conda/envs/sparse4d/bin/pip install --no-cache-dir --upgrade pip setuptools==76.0.0 wheel

RUN /opt/conda/envs/sparse4d/bin/pip install --no-cache-dir --no-deps \
    torch==${MODEL_TORCH_VERSION} torchvision==${MODEL_TORCHVISION_VERSION} torchaudio==${MODEL_TORCHAUDIO_VERSION} \
    --index-url https://download.pytorch.org/whl/cpu

RUN /opt/conda/envs/sparse4d/bin/pip install --no-cache-dir \
    filelock "typing-extensions>=4.10.0" "sympy>=1.13.3" networkx jinja2 "fsspec>=0.8.5" numpy pillow mpmath MarkupSafe

RUN /opt/conda/envs/sparse4d/bin/pip install --no-cache-dir torch-npu==${MODEL_TORCH_NPU_VERSION}

RUN /opt/conda/envs/sparse4d/bin/pip install --no-cache-dir -r /tmp/requirements.txt

RUN /opt/conda/envs/sparse4d/bin/pip install --no-cache-dir --force-reinstall --no-deps \
    /opt/DrivingSDK/dist/*.whl

RUN source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    source /opt/conda/etc/profile.d/conda.sh && \
    conda activate sparse4d && \
    bash /tmp/install_sparse4d.sh "${NPU_TYPE}"

RUN printf '%s\n' \
    'source /opt/conda/etc/profile.d/conda.sh' \
    '' \
    'case "$-" in' \
    '    *i*)' \
    '        printf "%s\n" "========================================"' \
    '        printf "%s\n" " Driving SDK Container Environment"' \
    '        printf "%s\n" "========================================"' \
    '        printf "%s\n" " Available conda environments:"' \
    '        conda env list' \
    '        printf "%s\n" " To activate an environment, run:"' \
    '        printf "%s\n" "   conda activate <env_name>"' \
    '        printf "%s\n" "========================================"' \
    '        ;;' \
    'esac' \
    >> ~/.bashrc
