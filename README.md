## Setup

This setup is for Python 3.8.10 on a Jetson Nano with JetPack 5.1.2.

### Python Environment Setup

#### Create and activate virtual environment
Create a Python 3.8 virtual environment and activate it.

```bash
python3.8 -m venv venv38
source venv38/bin/activate
```

#### Upgrade pip
Keep your package installer up to date to avoid install issues.

```bash
pip3 install --upgrade pip
```

#### Uninstall existing torch packages
Remove any existing torch-related packages before installing fresh versions.

```bash
python -m pip uninstall -y torch torchvision torchaudio
```

#### Install NVIDIA PyTorch wheel
Install the NVIDIA PyTorch wheel that is compatible with CUDA for JetPack 5.1.2.

```bash
python -m pip install --no-cache-dir \
  https://developer.download.nvidia.com/compute/redist/jp/v512/pytorch/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl
```

#### Install transformers and pillow
Install specific versions of transformers and pillow libraries.

```bash
pip install transformers==4.46.3 pillow==10.4.0
```

## Reset Virtual Environment

To reset the virtual environment, deactivate it, remove the existing environment, and create a new one.

```bash
deactivate
rm -rf venv38
python3.8 -m venv venv38
source venv38/bin/activate
```