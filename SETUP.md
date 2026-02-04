# Setup

## Dependencies

### WSL Ubuntu (only for Windows)
If using Windows, please install [WSL2 and Ubuntu](https://documentation.ubuntu.com/wsl/latest/howto/install-ubuntu-wsl2/).

Also install either the [WSL extention](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-wsl) or [Remote Development extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.vscode-remote-extensionpack) for VSCode to develop in WSL.

### Docker
#### Windows
Install the [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/) and [configure it for WSL](https://docs.docker.com/desktop/features/wsl/).

#### Linux (Ubuntu)
Uninstall all conflicting packages.
```bash
for pkg in docker.io docker-doc docker-compose docker-compose-v2 podman-docker containerd runc; do sudo apt-get remove $pkg; done
```

Set up Docker's `apt` repository.
```bash
# Add Docker's official GPG key:
sudo apt-get update
sudo apt-get install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

# Add the repository to Apt sources:
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
```

Install the Docker packages.
```bash
yes | sudo apt-get install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo docker run hello-world
```

Add to sudoer group.
```bash
sudo groupadd docker
sudo usermod -aG docker $USER
newgrp docker
```
**Restart your system**, then test the installation.
```bash
docker run hello-world
```

### Conda
#### Windows
Same as below under WSL Ubuntu.
#### Linux (Ubuntu)
```bash
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh
source ~/miniconda3/bin/activate
conda init --all
```

## Python environment
We can use either a python `venv` or a conda environment (recommended) for this project. Instructions for both are given below.

### PyTorch
If you would like to install the GPU version of PyTorch, go to the [official PyTorch install page](https://pytorch.org/get-started/locally/) and select your system with the `pip` option. Then copy the `--index-url` value into `requirements.txt` (if none present, remove it from `requirements.txt` as well).

### Conda environment (recommended)
```bash
conda env create -f environment.yaml
conda activate racing
```

### Python `venv`
Python version 3.10 or above is required.
```bash
environment='.racing'
python -m venv "$environment"
"$environment"/bin/python -m pip install -r requirements.txt
"$environment"/bin/python -m pip install -e ./packages/
source "$environment"/bin/activate
```

## GPU Support (Optional)

For faster training with CUDA-enabled GPUs, use the following `--index-url` in `requirements.txt`:
```bash
--index-url https://download.pytorch.org/whl/cu126
```