FROM continuumio/miniconda3:latest

WORKDIR /opt/evals

# ---- China mirrors (faster & more reliable) ----
ENV PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
RUN conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main && \
    conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge && \
    conda config --set show_channel_urls yes

RUN apt-get update && apt-get install -y \
    build-essential \
    make \
    gcc \
    zlib1g-dev \
    libffi-dev \
    libncurses5-dev \
    && rm -rf /var/lib/apt/lists/*

COPY environment.yml ./
COPY requirements.txt ./
RUN conda create -n alfworld-env python=3.11 pip -y && \
    conda run -n alfworld-env pip install "setuptools==78.1.1" && \
    conda run -n alfworld-env pip install --no-build-isolation visdom==0.2.4 && \
    conda run -n alfworld-env pip install -r requirements.txt && \
    conda clean -afy

SHELL ["conda", "run", "-n", "alfworld-env", "/bin/bash", "-c"]

CMD ["bash"]

