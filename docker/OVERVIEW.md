# DrivingSDK Docker Images

> English | [中文](https://gitcode.com/Ascend/DrivingSDK/blob/master/docker/OVERVIEW.zh.md)

## Quick Reference

- DrivingSDK is maintained by the [DrivingSDK team](https://gitcode.com/Ascend/DrivingSDK)
- Where to get help
  - [DrivingSDK repository](https://gitcode.com/Ascend/DrivingSDK)
  - [Issue Tracker](https://gitcode.com/Ascend/DrivingSDK/issues)
- Supported architectures: `x86_64` (AMD64), `aarch64` (ARM64)
- Supported operating systems: Ubuntu 22.04, openEuler 24.03
- Supported DrivingSDK versions: `26.3.0`, `26.2.0`, `26.1.0`, `26.0.0`, `7.3.0`

---

## DrivingSDK

DrivingSDK provides NPU-accelerated operators and runtime environments for autonomous-driving models based on Ascend CANN, PyTorch, and TorchNPU.

---

## Supported Tags and Dockerfile Links

### Tag Naming Rules

All DrivingSDK image tags follow this pattern:

```text
<drivingsdk-version>-<cann-version>-torch_npu<torchnpu-version>-<chip-series>-<os>-py<python-version>
```

The `8.5.1-*` and `9.0.0-*` directories are legacy tags whose names start with the CANN version. The `devel` directory is the source-build image.

| Field | Example values | Description |
| --- | --- | --- |
| `drivingsdk-version` | `26.3.0`, `26.2.0`, `26.1.0`, `26.0.0`, `7.3.0` | DrivingSDK version number |
| `cann-version` | `cann9.3.0`, `9.2.0`, `9.1.0`, `9.0.0`, `8.5.1` | CANN version number |
| `torchnpu-version` | `2.12.0`, `2.1.0.post17`, `2.7.1.post11`, `2.7.1.post6` | TorchNPU package version number |
| `chip-series` | `950`, `a3`, `910b` | Target Atlas chip series |
| `os` | `ubuntu22.04`, `openeuler24.03` | Base operating system |
| `python-version` | `py3.12`, `py3.11`, `py3.10`, `py3.8` | Python version |
| `devel` | `devel` | Special tag representing a development image |

### LATEST DrivingSDK `26.3.0`

The following table lists all images for the latest DrivingSDK 26.3.0 release. For all historical tags, see [Supported Tags](https://gitcode.com/Ascend/DrivingSDK/blob/master/docker/supported_tags.md).

| Tag | Dockerfile | Image contents |
| --- | --- | --- |
| `v26.3.0-cann9.3.0-torch_npu2.12.0-950-openeuler24.03-py3.12` | [Dockerfile](https://gitcode.com/Ascend/DrivingSDK/blob/master/docker/v26.3.0-cann9.3.0-torch_npu2.12.0-950-openeuler24.03-py3.12/Dockerfile) | PyTorch 2.12.0, TorchNPU 2.12.0, DrivingSDK, model environments |
| `v26.3.0-cann9.3.0-torch_npu2.12.0-950-ubuntu22.04-py3.12` | [Dockerfile](https://gitcode.com/Ascend/DrivingSDK/blob/master/docker/v26.3.0-cann9.3.0-torch_npu2.12.0-950-ubuntu22.04-py3.12/Dockerfile) | PyTorch 2.12.0, TorchNPU 2.12.0, DrivingSDK, model environments |
| `v26.3.0-cann9.3.0-torch_npu2.12.0-910b-openeuler24.03-py3.12` | [Dockerfile](https://gitcode.com/Ascend/DrivingSDK/blob/master/docker/v26.3.0-cann9.3.0-torch_npu2.12.0-910b-openeuler24.03-py3.12/Dockerfile) | PyTorch 2.12.0, TorchNPU 2.12.0, DrivingSDK, model environments |
| `v26.3.0-cann9.3.0-torch_npu2.12.0-910b-ubuntu22.04-py3.12` | [Dockerfile](https://gitcode.com/Ascend/DrivingSDK/blob/master/docker/v26.3.0-cann9.3.0-torch_npu2.12.0-910b-ubuntu22.04-py3.12/Dockerfile) | PyTorch 2.12.0, TorchNPU 2.12.0, DrivingSDK, model environments |
| `v26.3.0-cann9.3.0-torch_npu2.12.0-a3-openeuler24.03-py3.12` | [Dockerfile](https://gitcode.com/Ascend/DrivingSDK/blob/master/docker/v26.3.0-cann9.3.0-torch_npu2.12.0-a3-openeuler24.03-py3.12/Dockerfile) | PyTorch 2.12.0, TorchNPU 2.12.0, DrivingSDK, model environments |
| `v26.3.0-cann9.3.0-torch_npu2.12.0-a3-ubuntu22.04-py3.12` | [Dockerfile](https://gitcode.com/Ascend/DrivingSDK/blob/master/docker/v26.3.0-cann9.3.0-torch_npu2.12.0-a3-ubuntu22.04-py3.12/Dockerfile) | PyTorch 2.12.0, TorchNPU 2.12.0, DrivingSDK, model environments |

> **Note:** The default environment in these images uses PyTorch 2.12.0 and TorchNPU 26.3.0 (`torch_npu 2.12.0`). The model environments (`bevformer`, `bevfusion`, `sparse4d`) use PyTorch 2.7.1 and TorchNPU 26.2.0 (`torch_npu 2.7.1.post11`). The base images currently use CANN `9.3.0-beta.2`.

---

## Quick Start

### Prerequisites (optional)

#### Install Driver

Install an Ascend NPU driver compatible with the CANN version used by the selected Dockerfile. The driver is provided by the host and is not installed by these Dockerfiles.

---

### Running a DrivingSDK Container

```bash
docker run \
    --name drivingsdk_container \
    --device /dev/davinci0 \
    --device /dev/davinci_manager \
    --device /dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -it drivingsdk:v26.3.0-cann9.3.0-torch_npu2.12.0-910b-ubuntu22.04-py3.12 bash
```

### How to build

```bash
docker buildx build \
    -t drivingsdk:v26.3.0-cann9.3.0-torch_npu2.12.0-910b-ubuntu22.04-py3.12 \
    -f docker/v26.3.0-cann9.3.0-torch_npu2.12.0-910b-ubuntu22.04-py3.12/Dockerfile .
```

### Development

```dockerfile
# Add required software on top of a DrivingSDK image
FROM drivingsdk:v26.3.0-cann9.3.0-torch_npu2.12.0-910b-ubuntu22.04-py3.12

RUN apt-get update && apt-get install -y <package>
```

The `devel` image is intended for source development and builds the DrivingSDK 26.3.0 branch from source. It defaults to a CANN 9.3.0-beta.2 / 910b / openEuler 24.03 base with PyTorch 2.12.0, TorchNPU 2.12.0, and Python 3.12:

```bash
docker buildx build -t drivingsdk:devel -f docker/devel/Dockerfile .
```

## Security Risks

Please be aware of the following security risks when running in Docker containers:

- **Running as the root user:** Containers run as the root user by default, which may introduce security risks. It is recommended to create a non-privileged user for running applications in production environments.

## License

Refer to the repository license and the licenses of the pre-installed CANN, PyTorch, TorchNPU, Python, and system packages.

## Disclaimer

The released Ascend software images are community versions and are not intended for commercial accountability. They are provided solely as references for production practices.
