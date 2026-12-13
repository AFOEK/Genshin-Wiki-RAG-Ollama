# Genshin Impact Wiki Ollama RAG (Retrieval-Augmented Generation)

## Introduction

With the growing amount of Genshin Impact characters, weapons, artifacts, books, environments, quests, and items, this project utilizes Retrieval-Augmented Generation (RAG) to retrieve relevant game information before generating an answer using a Large Language Model (LLM).

The project is designed to run locally on a desktop, laptop, Raspberry Pi, or HPC environment. Embedding, retrieval, and answer generation are separate components. Users can use Ollama, llama.cpp, or custom Hybrid Quantum Parameter-Efficient Fine-Tuning (HQ-PEFT) retrievers according to their hardware and research requirements.

The main stacks used in this project are:
- Python 3.12 (Conda environment).
- SQLite3 for document, chunk, embedding, and lexical storage.
- FAISS, TurboVec, FTS5/BM25, and SPLADE for retrieval.
- Neo4j and spaCy for NLP-based knowledge graph construction and retrieval.
- Ollama or llama.cpp for model inference.
- PyTorch, Transformers, PennyLane, and Qiskit for custom retriever research.
- Kaggle API for external embedding computation, and SearXNG for optional dataset verification.

### Data sources

| Source | Method | Enabled in base configuration |
| --- | --- | --- |
| [Genshin Impact Fandom Wiki](https://genshin-impact.fandom.com/wiki/Genshin_Impact_Wiki) (`genshin_wiki`) | Wiki API | Yes |
| [KeqingMains Theorycrafting](https://keqingmains.com/) (`kqm_tcl`, `kqm_news`) | Git repositories | Yes |
| [Game8](https://game8.co/games/Genshin-Impact) (`game8`) | HTML crawling | Yes |
| [Genshin GG](https://genshin.gg/) (`genshin_gg`) | HTML crawling | Yes |
| [HoneyHunter](https://gensh.honeyhunterworld.com/?lang=EN) (`honey`) | HTML / optional browser fallback | No |

Other source definitions (`lunaris`, `naoka`, `homdgcat`, `hakushin`) are disabled; the current `main.py` does not implement their adapter kinds.

> [!WARNING]
> Don't enable additional sources or remove source filters without inspecting them. Some sources may contain leaked or datamined game information. Respect the source's access policies, rate limits, licenses, and redistribution terms. The project's software license does not grant permission to redistribute third-party game or wiki content.

## Table of contents

- [Introduction](#introduction)
  - [Data sources](#data-sources)
- [Pipeline structure](#pipeline-structure)
  - [Repository structure](#repository-structure)
- [Installation](#installation)
  - [Before starting](#before-starting)
  - [Linux (Debian / Ubuntu / Kubuntu / Raspberry Pi OS)](#linux-debian--ubuntu--kubuntu--raspberry-pi-os)
  - [Python environment (recommended: Conda)](#python-environment-recommended-conda)
  - [Python environment (alternative: venv)](#python-environment-alternative-venv)
  - [Windows](#windows)
  - [Installation sanity check](#installation-sanity-check)
  - [Ollama server setup](#ollama-server-setup)
    - [Optional Vulkan support](#optional-vulkan-support)
  - [llama.cpp server setup (optional)](#llamacpp-server-setup-optional)
  - [FAISS installation (optional source build)](#faiss-installation-optional-source-build)
  - [Enable NVIDIA CUDA acceleration (optional)](#enable-nvidia-cuda-acceleration-optional)
    - [1. Install and verify the NVIDIA driver](#1-install-and-verify-the-nvidia-driver)
    - [2. Enable CUDA in a Conda environment (recommended)](#2-enable-cuda-in-a-conda-environment-recommended)
    - [3. Alternative installation using pip and venv](#3-alternative-installation-using-pip-and-venv)
    - [4. Verify PyTorch and spaCy CUDA support](#4-verify-pytorch-and-spacy-cuda-support)
    - [5. Enable CUDA in the pipeline configuration](#5-enable-cuda-in-the-pipeline-configuration)
    - [6. Run and monitor GPU workloads](#6-run-and-monitor-gpu-workloads)
  - [One-shot installation scripts](#one-shot-installation-scripts)
- [Configuration](#configuration)
  - [Important first-run compatibility fixes](#important-first-run-compatibility-fixes)
  - [Dynamic configuration profiles](#dynamic-configuration-profiles)
  - [Storage setup](#storage-setup)
  - [Recommended first local configuration](#recommended-first-local-configuration)
  - [Frequently changed configuration sections](#frequently-changed-configuration-sections)
- [Usage](#usage)
  - [Main pipeline arguments](#main-pipeline-arguments)
  - [First run (crawl + local embedding + index)](#first-run-crawl--local-embedding--index)
  - [Update an existing corpus](#update-an-existing-corpus)
  - [Database repair and audit](#database-repair-and-audit)
  - [FAISS migration and audit](#faiss-migration-and-audit)
  - [TurboVec migration and audit](#turbovec-migration-and-audit)
  - [SPLADE migration](#splade-migration)
  - [FTS5 and parent-child records](#fts5-and-parent-child-records)
  - [Full local pipeline](#full-local-pipeline)
- [QnA test](#qna-test)
  - [QnA arguments](#qna-arguments)
  - [Available retrievers](#available-retrievers)
  - [Retrieval settings](#retrieval-settings)
- [NLP knowledge graph](#nlp-knowledge-graph)
  - [Neo4j installation](#neo4j-installation)
  - [NLP dependencies](#nlp-dependencies)
  - [Graph configuration](#graph-configuration)
  - [Automatic entity catalog](#automatic-entity-catalog)
  - [Graph synchronization](#graph-synchronization)
  - [Graph schema and verification](#graph-schema-and-verification)
- [Custom HQ-PEFT embedding support](#custom-hq-peft-embedding-support)
  - [Model setup](#model-setup)
  - [Embedding-only execution](#embedding-only-execution)
  - [Workspace and index construction](#workspace-and-index-construction)
- [Kaggle embedding support](#kaggle-embedding-support)
  - [Kaggle setup](#kaggle-setup)
  - [Export and upload](#export-and-upload)
  - [Pull Kaggle results](#pull-kaggle-results)
- [Parameter Efficient Fine-Tuning (PEFT)](#parameter-efficient-fine-tuning-peft)
  - [Dataset creation](#dataset-creation)
  - [Combine existing datasets](#combine-existing-datasets)
  - [Dataset validation pipeline](#dataset-validation-pipeline)
  - [Split training and validation data](#split-training-and-validation-data)
  - [Train PEFT adapters](#train-peft-adapters)
  - [LambdaMART retrieval reranker](#lambdamart-retrieval-reranker)
- [Retrieval benchmarks](#retrieval-benchmarks)
  - [Generate a fixed retrieval test set](#generate-a-fixed-retrieval-test-set)
  - [Benchmark the baseline](#benchmark-the-baseline)
  - [Benchmark exported HQ-PEFT models](#benchmark-exported-hq-peft-models)
- [Internet blind validation](#internet-blind-validation)
  - [SearXNG setup](#searxng-setup)
  - [Run blind verification](#run-blind-verification)
- [One-for-all script](#one-for-all-script)
  - [Cron job example](#cron-job-example)
- [Troubleshooting](#troubleshooting)
- [To-do list](#to-do-list)
- [License](#license)
- [Foot note](#foot-note)

## Pipeline structure

```mermaid
flowchart TD
    A[Data sources] --> B[Crawl and clean]
    B --> C[Chunking]
    C --> D[(SQLite3)]
    C --> E[Embedding provider]
    E --> D
    D --> F[FAISS]
    D --> G[TurboVec]
    D --> H[FTS5 / BM25]
    D --> I[SPLADE]
    D --> J[Parent-child mapping]
    D --> K[Entity catalog and NLP extraction]
    K --> L[(Neo4j)]
    M[User question] --> N[Query processing and retrieval]
    F --> N
    G --> N
    H --> N
    I --> N
    L --> N
    N --> O[Fusion and reranking]
    J --> P[Context expansion]
    O --> P
    P --> Q[Answer generation]
    Q --> R[Answer / optional claim validation]
```

`rag/main.py` is the main entry point for the data pipeline. It controls crawling, embedding, repair, indexing, audits, and graph synchronization. Individual graph components are modules and do not need to be executed separately.

`rag/test.py` is the entry point for testing QnA. The fine-tuning and Kaggle tools have their own existing entry points.

### Repository structure

```text
Genshin-Wiki-RAG-Ollama/
├── ReadMe.md
├── environment.yml
├── requirements.txt
├── .env.example
├── setup.sh
├── setup.ps1
├── run_pipeline.sh
├── profile/
│   ├── default.yaml
│   ├── hpc.yaml
│   └── rpi.yaml
├── rag/
│   ├── config.yaml
│   ├── main.py
│   ├── test.py
│   ├── adapters/           # Wiki API, Git and HTML crawlers
│   ├── core/               # SQLite, configuration, embeddings and indexes
│   ├── graph/              # Entity catalog, NLP, Neo4j and graph rules
│   ├── qna/                # Retrieval, reranking and answer generation
│   └── utils/              # Cleaning, filtering, repair, auditing and logging
├── kaggle_tools/           # Chunk export, upload and result import
├── fine_tune/
│   ├── custom_peft/         # Classical and hybrid quantum adapters
│   ├── internet_validation/ # Blind external verification
│   └── ...                  # Dataset generation, validation and training
└── external/searxng/        # SearXNG settings and archive extraction helper
```

Generated data, model weights, external servers and completed training checkpoints are not bundled with the repository.

## Installation

### Before starting

Use Python 3.12 and a dedicated Python environment. A CPU installation is sufficient to start using the local Ollama pipeline. GPU acceleration is optional. Full corpus indexing, large models, training, and multiple embedding workspaces can require substantial RAM, VRAM, disk space, and processing time.

For first-time users, start with Ollama, SQLite and FAISS/BM25. Neo4j, SPLADE, Kaggle and the training pipeline can be configured afterward.

All commands below assume the terminal is at the repository root unless stated otherwise. Use `python` from the activated environment; on Linux `python3` can also be used if it resolves to that environment.

### Linux (Debian / Ubuntu / Kubuntu / Raspberry Pi OS)

Install the system dependencies:

```shell
sudo apt update
sudo apt install -y git curl ca-certificates python3 python3-venv python3-pip sqlite3 build-essential pkg-config libxml2-dev libxslt1-dev libffi-dev libssl-dev unzip jq libopenblas-dev
```

For optional source builds of FAISS or llama.cpp, install CMake and any required BLAS, Vulkan or CUDA development packages separately.

Clone the repository:

```shell
git clone https://github.com/AFOEK/Genshin-Wiki-RAG-Ollama.git
cd Genshin-Wiki-RAG-Ollama
```

### Python environment (recommended: Conda)

Install [Miniforge](https://github.com/conda-forge/miniforge) for your operating system and CPU architecture, then create the environment:

```shell
conda env create -f environment.yml
conda activate rag
```

The supplied [`environment.yml`](environment.yml) contains the scientific stack, spaCy, CPU PyTorch, CPU FAISS, Neo4j client, Transformers and quantum research dependencies.

For an existing environment:

```shell
conda env update -n rag -f environment.yml
conda activate rag
```

Do not run `pip install -r requirements.txt` over the Conda environment blindly. In particular, installing a second FAISS or incompatible NumPy build into the same environment can break native imports.

If using a GPU, install PyTorch and spaCy GPU dependencies compatible with the actual CUDA driver, platform and Python version. Refer to [PyTorch installation](https://pytorch.org/get-started/locally/) and [spaCy installation](https://spacy.io/usage). The environment file explicitly requests a CPU PyTorch build; it does not enable CUDA just because a GPU is installed.

### Python environment (alternative: venv)

With a compatible Python 3.12 installation:

```shell
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install faiss-cpu spacy filelock python-dotenv
```

The requirements file is not a complete lockfile for every optional component. Install optional packages for the workflows you actually use (see the relevant sections). On ARM or a platform without compatible wheels, some packages, especially TurboVec and FAISS, may need a supported alternative build. The main entry point imports index modules at startup even when a particular migration flag is off.

### Windows

Install Git and Miniforge/Miniconda. For example, with WinGet:

```powershell
winget --version
winget install --id Git.Git -e
winget install --id Anaconda.Miniconda3 -e
```

Open a new Conda-enabled terminal, or initialize PowerShell using `conda init powershell` and reopen it.

```powershell
git clone https://github.com/AFOEK/Genshin-Wiki-RAG-Ollama.git
Set-Location Genshin-Wiki-RAG-Ollama
conda env create -f environment.yml
conda activate rag
```

If using a venv on Windows instead:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install faiss-cpu spacy filelock python-dotenv
```

> [!NOTE]
> Windows FAISS installations can fail with DLL or ABI errors. Start with CPU FAISS in a clean environment. Avoid mixing Conda and pip FAISS builds. `faiss-gpu` is not a guaranteed native Windows installation option.

### Installation sanity check

```shell
python --version
python -c "import sqlite3, numpy, torch, faiss, spacy, turbovec, neo4j; print('SQLite:', sqlite3.sqlite_version); print('FAISS:', faiss.__version__); print('CUDA:', torch.cuda.is_available())"
python -c "import sqlite3; c=sqlite3.connect(':memory:'); c.execute('CREATE VIRTUAL TABLE test USING fts5(text)'); print('FTS5 OK')"
python -m pip check
```

If dependency installation fails, resolve the error before starting a corpus build. Package availability depends on operating system and architecture.

### Ollama server setup

Ollama is the default model provider. Install it using the [official Ollama installation guide](https://ollama.com/download).

Linux:

```shell
curl -fsSL https://ollama.com/install.sh | sh
```

Windows: install from the official Windows download or use the installer:

```powershell
irm https://ollama.com/install.ps1 | iex
```

Start `ollama serve` in a separate terminal if Ollama is not already running. On a Linux system service installation, use `sudo systemctl start ollama` instead.

Pull the models configured for the basic pipeline:

```shell
ollama pull llama3.2:3b
ollama pull snowflake-arctic-embed2:568m
ollama list
```

For the Raspberry Pi profile, the configured embedding model is different:

```shell
ollama pull all-minilm:latest
```

Verify the server at the default address `http://localhost:11434`.

Linux:

```shell
curl http://127.0.0.1:11434/api/tags
```

Windows:

```powershell
Invoke-RestMethod http://127.0.0.1:11434/api/tags
```

The base configuration also refers to `qwen3.5:9b` for query decomposition, expansion and HyDE, and `qwen3.8:27b` for multi-hop and claim validation. These are configured model tags, not guaranteed available models. Select installed models that your hardware and Ollama server support, or disable the optional stages as shown in the configuration section. The dataset generator and validators also have independent model settings.

#### Optional Vulkan support

On an Ollama installation that supports Vulkan, for Linux system services:

```shell
sudo systemctl edit ollama.service
```

Add:

```ini
[Service]
Environment="OLLAMA_VULKAN=1"
```

Reload and restart:

```shell
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

For a manually started Windows server, stop the existing Ollama process first:

```powershell
$env:OLLAMA_VULKAN = "1"
ollama serve
```

Vulkan availability and performance depend on the Ollama build and hardware. It is not required for this project.

### llama.cpp server setup (optional)

This project supports an alternative HTTP inference backend using llama.cpp. It expects a chat server and an embedding server. Obtain compatible GGUF models first; an arbitrary chat GGUF is not necessarily suitable for embeddings.

Clone and build [llama.cpp](https://github.com/ggml-org/llama.cpp):

```shell
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build
cmake --build build --config Release -j4
```

For optional acceleration, use the corresponding CMake option instead of the plain configure command:

| Backend | CMake option |
| --- | --- |
| OpenBLAS | `-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS` |
| Vulkan | `-DGGML_VULKAN=ON` |
| CUDA | `-DGGML_CUDA=ON` |
| ARM KleidiAI | `-DGGML_CPU_KLEIDIAI=ON` |

Use the [official llama.cpp build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) for platform-specific dependencies.

Example CPU servers in two terminals (replace the paths; executable location varies by build):

```shell
./build/bin/llama-server -m /opt/models/llama-3.2-3b-instruct.gguf --host 127.0.0.1 --port 8081
```

```shell
./build/bin/llama-server -m /opt/models/all-minilm-l6-v2.gguf --embedding --host 127.0.0.1 --port 8082
```

Check the embedding model's required pooling and server options. Configure `llamacpp.base_url`, `llamacpp.embedding_url`, `llamacpp.qa_model`, and `llamacpp.embedding_model` in YAML to match the running servers. Set `runtime.embedding_provider` and `runtime.qa_provider` to `llamacpp`. The YAML does not start the servers or set their GPU offload automatically.

Return to the RAG repository root before running its Python scripts.

### FAISS installation (optional source build)

The supplied Conda environment already installs CPU FAISS. If a source build is necessary, install the compiler and BLAS dependencies:

```shell
sudo apt install -y git cmake build-essential pkg-config python3-dev libopenblas-dev liblapack-dev swig
git clone https://github.com/facebookresearch/faiss.git
cd faiss
cmake -B build -DFAISS_ENABLE_PYTHON=ON -DFAISS_ENABLE_GPU=OFF -DBUILD_TESTING=OFF -DFAISS_ENABLE_C_API=OFF -DBLA_VENDOR=OpenBLAS
cmake --build build -j4
```

Follow the [FAISS installation guide](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md) for installing the Python binding from the build tree. Use a separate environment for testing a source build. GPU support requires a compatible toolchain; CPU FAISS can index GPU-generated embeddings.

### Enable NVIDIA CUDA acceleration (optional)

The supplied [`environment.yml`](environment.yml) explicitly installs CPU PyTorch (`pytorch=2.10.*=*cpu*`) and CPU FAISS. This is intentional so the default environment can run without an NVIDIA GPU. CUDA is optional and must be configured separately. The instructions below target NVIDIA GPU systems running Windows or Linux; Raspberry Pi, AMD and Intel GPUs should not use this CUDA setup.

#### 1. Install and verify the NVIDIA driver

Install a compatible NVIDIA driver for your GPU and operating system from the [NVIDIA driver download page](https://www.nvidia.com/en-us/drivers/). On Linux, use the distribution's recommended NVIDIA driver packages where available. Reboot if required, then run:

```shell
nvidia-smi
```

The command should display the GPU name, driver version, available VRAM and supported CUDA version. The CUDA version displayed by `nvidia-smi` describes driver support; it does not confirm that the CUDA Toolkit or a CUDA-enabled PyTorch build is installed.

A separate system-wide CUDA Toolkit is normally unnecessary when installing prebuilt PyTorch and CuPy packages with their runtime dependencies. It may be required for compiling CUDA extensions, GPU FAISS or llama.cpp from source. See [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/).

For RTX 50-series (Blackwell) GPUs, use a build that supports the GPU architecture, such as an appropriate CUDA 12.8 or newer build. Use a current driver compatible with the selected runtime.

#### 2. Enable CUDA in a Conda environment (recommended)

Keep the original CPU environment intact. Copy `environment.yml` to `environment_cuda.yml` (do not edit the original), change `name: rag` to `name: rag-cuda`, and replace the CPU PyTorch dependency:

```yaml
  - pytorch=2.10.*=*cpu*
```

with the following entries under the existing `dependencies` list:

```yaml
  - pytorch-gpu=2.10.*
  - cuda-version=12
  - cupy
```

Keep the `conda-forge` channel and `faiss-cpu=1.14.3` dependency unchanged. The CUDA 12 major-version constraint lets the solver select a compatible minor version; verify that the selected build supports your GPU (12.8 or newer for Blackwell). A more specific pin, e.g. `cuda-version=12.9`, can be used if compatible builds exist for your platform and driver. Do not keep both CPU and GPU PyTorch specifications in the file.

From the repository root:

```shell
conda env create -f environment_cuda.yml
conda activate rag-cuda
```

If Conda cannot solve the environment, check available builds using:

```shell
conda search -c conda-forge "pytorch-gpu=2.10.*"
conda info
```

Package availability varies by platform, Python version and CUDA version. Do not force an incompatible solver result or install pip PyTorch over Conda PyTorch. Refer to [conda-forge CUDA packages](https://conda-forge.org/docs/user/cuda/) and [CuPy installation](https://docs.cupy.dev/en/stable/install.html). Use the venv alternative below if the required Conda build is unavailable.

> [!NOTE]
> Use `environment_cuda.yml` when updating this GPU environment. Updating it with the original `environment.yml` can reinstall CPU PyTorch.

#### 3. Alternative installation using pip and venv

Use a separate venv (see the Python environment and Windows sections below for activation). Install the normal project dependencies first, then select an official CUDA-enabled PyTorch wheel. For Python 3.12 on supported Windows/Linux x86-64 systems, the following is an example matching the PyTorch 2.10 version family used by this repository:

```shell
python -m pip install --upgrade pip
python -m pip uninstall -y torch
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
```

For spaCy GPU support in this pip-only environment, install the matching CuPy package with CUDA runtime dependencies:

```shell
python -m pip install "cupy-cuda12x[ctk]"
```

Do not install multiple CuPy distributions in the same environment. If torchvision or torchaudio are already installed, ensure their versions and CUDA builds match PyTorch (2.10.0 pairs with torchvision 0.25.0 and torchaudio 2.10.0). They are not required merely to enable this repository's text-processing pipeline. See the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) and [previous versions](https://pytorch.org/get-started/previous-versions/) for supported alternatives. Do not use these pip replacement commands inside the Conda-managed PyTorch environment above.

#### 4. Verify PyTorch and spaCy CUDA support

Run the following commands inside the selected GPU environment:

```shell
python -c "import sys, torch; print('Python:', sys.executable); print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0)); print('Capability:', torch.cuda.get_device_capability(0)); x=torch.randn(512,512,device='cuda'); print('CUDA matmul:', (x@x).device); torch.cuda.synchronize()"
python -c "import cupy; print('CuPy:', cupy.__version__); print(cupy.arange(10).sum().item())"
python -c "import spacy; spacy.require_gpu(); print('spaCy CUDA OK')"
python -m pip check
```

Expected results include `CUDA available: True`, the NVIDIA GPU name and `CUDA matmul: cuda:0`. The tensor operation is important: detecting the GPU does not guarantee that the installed build supports its architecture.

If transformer-based graph extraction is required, install the transformer pipeline in the same environment:

```shell
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_trf
python -m spacy validate
python -c "import spacy; spacy.require_gpu(); nlp=spacy.load('en_core_web_trf', exclude=['ner']); print([(t.text,t.dep_) for t in nlp('Albedo was created by Rhinedottir.')])"
```

The transformer pipeline pulls its compatible dependencies; review any package changes and repeat the CUDA verification afterward. The graph extractor can also use `en_core_web_sm` without transformer weights. See [spaCy installation](https://spacy.io/usage).

#### 5. Enable CUDA in the pipeline configuration

Merge these partial settings into the selected device profile (see [Dynamic configuration profiles](#dynamic-configuration-profiles)). Preserve the other settings and enable the relevant optional component only when needed.

```yaml
splade:
  device: cuda
  batch_size: 16

quantum_peft:
  device: cuda
  batch_size: 8

neo4j:
  nlp:
    model: en_core_web_trf
    device: cuda
    batch_size: 8
    workers: 1
```

These batch sizes are conservative starting values, not hardware requirements. Increase them after measuring VRAM usage. The graph settings require the NLP configuration forwarding fix described in [Graph compatibility fixes for this revision](#graph-compatibility-fixes-for-this-revision).

| Component | CUDA configuration |
| --- | --- |
| SPLADE | `splade.device: cuda` or `auto` |
| HQ-PEFT | `quantum_peft.device: cuda` or `auto`; applies to the supported encoder operations, not necessarily the quantum simulator |
| NLP graph | `neo4j.nlp.device: cuda` or `auto`; CuPy required for GPU execution |
| Ollama | GPU acceleration is managed by the Ollama server |
| llama.cpp | Requires a CUDA-enabled build and server GPU-offload options |
| FAISS | Remains CPU-based with the supplied `faiss-cpu` dependency |
| SQLite / FTS5 / Neo4j | Installing CUDA does not move database operations to GPU |

`runtime.accelerator` is not a global PyTorch CUDA switch. Device settings are component-specific. An explicit `cuda` request should be used only after the corresponding GPU test succeeds. To return to CPU execution, set the three `device` fields above to `cpu` and use `en_core_web_sm` for the graph if lower memory usage is desired.

#### 6. Run and monitor GPU workloads

For example, to migrate the SPLADE index after the corpus has been populated (`splade.enabled` must be true):

```shell
python rag/main.py --PROFILE=default --DB_CRAWL=False --DB_REPAIR=False --DB_AUDIT=False --SPLADE_MIGRATE=True
```

In a separate terminal:

```shell
nvidia-smi -l 1
```

For Ollama, run `ollama ps` while a model is loaded to inspect CPU/GPU placement. Ollama can use the GPU even when the Python environment uses CPU PyTorch. On HPC, run the CUDA verification inside an allocated GPU job, not just on the login node. Use the cluster's supported driver/runtime and module policy; do not install system drivers yourself.

If CUDA is unavailable, check the active Python executable, driver, PyTorch build and GPU architecture first. If GPU memory is exhausted, reduce the batch size, keep spaCy workers at 1, and avoid running multiple large models simultaneously. Do not delete or rebuild existing indexes merely to change the computation device; rebuild when the actual embedding model or index format changes, or when validation detects an incompatibility.

### One-shot installation scripts

The repository includes [`setup.sh`](setup.sh) and [`setup.ps1`](setup.ps1) for installing tools, cloning/updating the repository, creating/updating Conda, starting Ollama, and pulling models.

Review the scripts before running them. They use a repository location under the user's Documents directory and pull several large models. The Linux script has `RUN_SPLADE_MIGRATION=true` and `RUN_DATASET_CREATION=true` by default; set both to `false` in the script for a setup-only run. The scripts are not required for manual installation.

```shell
bash setup.sh
```

```powershell
.\setup.ps1
```

## Configuration

The base configuration is [`rag/config.yaml`](rag/config.yaml). The main pipeline also supports device-specific profiles through [`rag/core/config.py`](rag/core/config.py).

### Important first-run compatibility fixes

The current source is under development. Before the first run, fix the profile path mismatch below. Graph and PEFT-specific compatibility notes are provided in their respective sections. These are required source changes/workarounds, not additional command-line flags.

The repository contains `profile/default.yaml`, `profile/hpc.yaml`, and `profile/rpi.yaml`, while the loader currently expects `rag/config_default.yaml`, `rag/config_hpc.yaml`, and `rag/config_rpi5.yaml`.

Either fix the profile lookup in `load_config()` or copy the files to the expected locations. For example, from the repository root:

Linux:

```shell
cp profile/default.yaml rag/config_default.yaml
cp profile/hpc.yaml rag/config_hpc.yaml
cp profile/rpi.yaml rag/config_rpi5.yaml
```

Windows:

```powershell
Copy-Item profile/default.yaml rag/config_default.yaml
Copy-Item profile/hpc.yaml rag/config_hpc.yaml
Copy-Item profile/rpi.yaml rag/config_rpi5.yaml
```

Edit the copies in `rag/` when following this approach.

### Dynamic configuration profiles

| Profile | Intended hardware | Embedding provider in supplied profile |
| --- | --- | --- |
| `default` | Desktop / laptop | Ollama, Snowflake Arctic Embed |
| `rpi5` | Raspberry Pi / low-resource CPU | Ollama, MiniLM |
| `hpc` | HPC / SLURM | `quantum_peft` |

The profile selection priority is `--PROFILE`, then `RAG_PROFILE`, then `hpc` if `SLURM_JOB_ID` exists, otherwise `default`. Nested YAML mappings are merged with the base configuration. Source-specific overrides use the `source_overrides` mapping and preserve the other source entries.

The main pipeline supports these environment variables:

| Variable | Overrides |
| --- | --- |
| `RAG_PROFILE` | Device profile |
| `RAG_STORAGE_ROOT` | `storage.primary_root` |
| `RAG_EMBEDDING_PROVIDER` | `runtime.embedding_provider` |
| `RAG_HQ_MODEL_DIR` | `quantum_peft.model_dir` |
| `RAG_HQ_MODEL_ID` | `quantum_peft.model_id` |
| `RAG_OLLAMA_EMBEDDING_MODEL` | `ollama.embedding_model` |
| `RAG_OLLAMA_URL` | `ollama.base_url` |

The `hpc` profile requires `SCRATCH` to be defined or its primary path to be edited. For a normal non-HPC installation choose `default` or `rpi5`.

> [!NOTE]
> Currently `rag/test.py` and several Kaggle/fine-tuning tools read YAML directly rather than through the dynamic profile loader. `RAG_PROFILE` and `RAG_STORAGE_ROOT` do not automatically affect those entry points. Use an explicit, effective YAML for tools with `--config`; for tools with a hardcoded `rag/config.yaml`, make that base file match the desired corpus and settings before running them. Do not assume a QnA test uses the last profile selected by `main.py`.

One way to create an effective configuration for QnA testing (after fixing the profile filenames):

```shell
python -c "from rag.core.config import load_config; import yaml; from pathlib import Path; Path('rag/config_effective.yaml').write_text(yaml.safe_dump(load_config('default'), sort_keys=False), encoding='utf-8')"
```

Recreate it after changing the profile or relevant environment variables. The example selects `default`; use the correct profile for your device.

### Storage setup

Before using the Python script, configure the data directory. The storage resolver uses the primary root if it already exists and is writable (and the optional `primary_mount` is valid). Otherwise, it tries the secondary root, creating it if needed.

Example Linux configuration in the selected profile:

```yaml
storage:
  primary_root: /mnt/ssd/genshin_rag
  secondary_root: $HOME/genshin_rag
```

Example Windows configuration:

```yaml
storage:
  primary_root: D:/genshin_rag
  secondary_root: C:/Users/YOUR_USERNAME/genshin_rag
```

Create the chosen primary directory before running the pipeline. Check the resolved path in the `[PATH]` and `[DB]` logs.

The base file defines paths relative to the selected storage root:

```yaml
db_path: data/genshin_rag.db
faiss_path: data/faiss

turbovec:
  path: data/turbovec

splade:
  path: data/splade
```

A typical generated storage structure is:

```text
<STORAGE_ROOT>/
└── data/
    ├── genshin_rag.db
    ├── faiss/
    │   └── current/
    ├── turbovec/
    │   └── current/
    ├── splade/
    │   └── current/
    ├── embedding_workspaces/
    ├── cache/
    └── models/
```

Not every configuration path is storage-relative: graph catalog paths are relative to `rag/graph/`, and some research tools use repository-relative paths. Prefer absolute paths for external datasets and model exports.

### Recommended first local configuration

For an initial local run without optional graph or large-model stages, merge these values into the base and/or selected profile. These are partial YAML sections; preserve the other keys.

```yaml
runtime:
  embedding_provider: ollama
  qa_provider: ollama
  faiss_expected_model: runtime
  faiss_model_mismatch: error

ollama:
  base_url: http://localhost:11434
  embedding_model: snowflake-arctic-embed2:568m
  qa_model: llama3.2:3b

embedding_workspace:
  enabled: false

quantum_peft:
  auto_prepare: false

neo4j:
  enabled: false

query_decomposition:
  enabled: false

query_expansion:
  enabled: false

multi_hop:
  enabled: false

hyde:
  enabled: false

unsupported_claim_detection:
  enabled: false
```

The supplied base `faiss_expected_model` is `kaggle`, so change it to `runtime` when indexing and querying locally generated embeddings. It is not safe to ignore model mismatches: even embeddings with identical dimensions may be incompatible.

Keep workspaces disabled while crawling and repairing the canonical database. The Pi profile changes the embedding model; do not use it to append MiniLM vectors to a corpus already embedded with Snowflake. Use separate storage or model-specific workspaces.

### Frequently changed configuration sections

| Section | Purpose |
| --- | --- |
| `storage`, `db_path`, `faiss_path` | Local database and index locations |
| `runtime` | Embedding and generation providers; model identity checking |
| `ollama`, `llamacpp` | Model names, servers, timeouts and generation settings |
| `pipeline` | Chunking and maximum embedding text length |
| `crawler`, `threading` | Crawl concurrency, embedding workers, queues and batches |
| `embedding_prompts` | Model-specific query/document prefixes |
| `faiss` | Index type and metric |
| `turbovec` | Quantization, calibration and index build settings |
| `splade` | Learned sparse model, device, shard and batch settings |
| `fts5`, `parent_child` | Lexical indexing and parent-child records |
| `neo4j` | Graph connection, NLP model, entity catalog and retrieval |
| `retrieval`, `reranker`, `context_expansion` | Retrieval depth, reranking and surrounding context |
| `query_decomposition`, `query_expansion`, `multi_hop`, `hyde` | Optional query processing |
| `retrieval_cache`, `retrieval_metrics` | Retrieval caching and metrics |
| `unsupported_claim_detection` | Optional answer validation and repair |
| `dataset_creation`, `dataset_validation`, `dataset_split`, `peft` | Research and training |
| `logging` | Log level and rotating log file (null for console only) |

The base chunk configuration is `chunk_size: 2500`, `chunk_overlap: 1500`, `max_embed_chars: 2500`, `min_embed_chars: 100`, and `archive_raw: true`. These are character-based limits, not the encoder's token limit. A model can truncate text further. Changing chunking or embedding preprocessing may require corpus/index rebuilding; preserve the original corpus for research.

## Usage

The main entry point is [`rag/main.py`](rag/main.py). Use:

```shell
python rag/main.py --help
```

All boolean flags in `main.py` take a value (for example `--DB_CRAWL=False`). Accepted true values are `1`, `true`, `yes`, `y`, and `on`, case-insensitive. Integer limits are numbers, not booleans. Flag names are case-sensitive.

### Main pipeline arguments

| Argument | Default | Function |
| --- | --- | --- |
| `--PROFILE` | None (automatic) | `default`, `rpi5`, or `hpc` |
| `--CONFIG` | None | Alternative base YAML; the selected profile is still applied |
| `--BACKEND` | None | Embedding backend override: `ollama`, `llamacpp`, `llama.cpp`, `quantum_peft` |
| `--DB_CRAWL` | True | Fetch enabled sources, clean/chunk documents and embed new/changed chunks |
| `--DB_AUDIT` | True | Audit database integrity |
| `--DB_REPAIR` | True | Repair missing active chunks or embeddings |
| `--EMBED_ONLY` | False | Embed existing corpus in a model-specific workspace; return before index migration |
| `--FAISS_MIGRATE` | False | Build FAISS from SQLite dense embeddings |
| `--FAISS_AUDIT` | False | Audit FAISS against SQLite |
| `--FAISS_OVERWRITE` | False | Allow rebuilding/replacing existing FAISS index |
| `--TURBOVEC_MIGRATE` | False | Build quantized TurboVec index from SQLite dense embeddings |
| `--TURBOVEC_AUDIT` | False | Audit TurboVec against SQLite |
| `--TURBOVEC_OVERWRITE` | False | Allow replacing the existing TurboVec index |
| `--SPLADE_MIGRATE` | False | Encode active chunk text into a learned sparse index |
| `--SPLADE_OVERWRITE` | False | Rebuild existing SPLADE records |
| `--SPLADE_LIMIT` | None | Integer limit for SPLADE build |
| `--FTS_SYNC` | False | Synchronize dirty lexical records |
| `--FTS_INIT` | False | Mark all active documents dirty before FTS5 synchronization |
| `--FTS_REBUILD` | False | Full FTS5 rebuild |
| `--PARENT_SYNC` | False | Synchronize dirty parent-child records |
| `--PARENT_INIT` | False | Mark all active documents dirty before parent synchronization |
| `--PARENT_REBUILD` | False | Full parent-child rebuild |
| `--GRAPH_SYNC` | False | Generate catalog if enabled and synchronize Neo4j |
| `--GRAPH_FORCE` | False | Reprocess graph chunks even when unchanged |
| `--GRAPH_PRUNE` | True | Allow stale graph pruning after successful full synchronization |
| `--GRAPH_LIMIT` | None | Positive integer limit on successful graph chunk updates |

`--DB_CRAWL`, `--DB_AUDIT`, and `--DB_REPAIR` are enabled by default. Turn off all three explicitly when running an isolated index or graph operation. Crawling and repair also trigger FTS5 and parent synchronization automatically. The rebuild flags take precedence over the corresponding init/sync flags.

`--EMBED_ONLY=True` returns early; flags for graph, repair or index construction are not executed in that run. In normal HQ-PEFT mode, select the provider in YAML and omit `--BACKEND`.

### First run (crawl + local embedding + index)

For a new installation, use the first local configuration above. Optionally set a small `max_pages` in the wiki source and disable other sources temporarily for a smoke test. Restore the intended source settings for the full corpus; check the source-specific crawl state before expanding a limited run.

Start Ollama and run:

```shell
python rag/main.py --PROFILE=default --DB_CRAWL=True --DB_REPAIR=True --DB_AUDIT=True --FTS_INIT=True --PARENT_INIT=True
```

Build the dense FAISS index:

```shell
python rag/main.py --PROFILE=default --DB_CRAWL=False --DB_REPAIR=False --DB_AUDIT=False --FAISS_MIGRATE=True --FAISS_AUDIT=True
```

Generate `rag/config_effective.yaml` as shown above, then test:

```shell
python rag/test.py --config rag/config_effective.yaml --retriever hybrid --question "What is Zhongli's signature weapon?"
```

A new database may require a long crawl and embedding run. Do not assume a failed or interrupted operation generated a complete corpus.

### Update an existing corpus

```shell
python rag/main.py --PROFILE=default --DB_CRAWL=True --DB_REPAIR=True --DB_AUDIT=True --FTS_SYNC=True --PARENT_SYNC=True --FAISS_MIGRATE=True --FAISS_OVERWRITE=True --FAISS_AUDIT=True
```

Use the same embedding model as the existing corpus. Rebuild other indexes you use after corpus changes.

### Database repair and audit

```shell
python rag/main.py --DB_CRAWL=False --DB_REPAIR=True --DB_AUDIT=True --FTS_SYNC=True --PARENT_SYNC=True
```

Repair requires a working embedding backend for missing embeddings. It is not a general migration from one embedding model to another.

### FAISS migration and audit

```shell
python rag/main.py --DB_CRAWL=False --DB_REPAIR=False --DB_AUDIT=False --FAISS_MIGRATE=True --FAISS_OVERWRITE=True --FAISS_AUDIT=True
```

### TurboVec migration and audit

```shell
python rag/main.py --DB_CRAWL=False --DB_REPAIR=False --DB_AUDIT=False --TURBOVEC_MIGRATE=True --TURBOVEC_OVERWRITE=True --TURBOVEC_AUDIT=True
```

TurboVec uses the dense embeddings already stored in SQLite. `turbovec.model_source` must match their provenance, and the query encoder must match the index.

### SPLADE migration

SPLADE is different from dense-vector migration. It uses the configured Hugging Face sparse model (base: `naver/splade-v3`) to encode chunk text independently of existing SQLite embeddings.

Ensure `splade.enabled: true`. Set `splade.device: cpu` on CPU-only machines; the default desktop profile requests CUDA.

```shell
python rag/main.py --DB_CRAWL=False --DB_REPAIR=False --DB_AUDIT=False --SPLADE_MIGRATE=True --SPLADE_OVERWRITE=True
```

A limited test:

```shell
python rag/main.py --DB_CRAWL=False --DB_REPAIR=False --DB_AUDIT=False --SPLADE_MIGRATE=True --SPLADE_OVERWRITE=True --SPLADE_LIMIT=1000
```

A limited index is not a complete index. Use `--SPLADE_OVERWRITE=True` with no limit when building the complete index afterward.

### FTS5 and parent-child records

```shell
python rag/main.py --DB_CRAWL=False --DB_REPAIR=False --DB_AUDIT=False --FTS_REBUILD=True --PARENT_REBUILD=True
```

Full rebuilds may be expensive. For ordinary updates, use `--FTS_SYNC=True --PARENT_SYNC=True`.

### Full local pipeline

Once the individual stages have been tested, with the relevant optional components installed and enabled:

```shell
python rag/main.py --PROFILE=default --DB_CRAWL=True --DB_REPAIR=True --DB_AUDIT=True --FTS_SYNC=True --PARENT_SYNC=True --FAISS_MIGRATE=True --FAISS_OVERWRITE=True --FAISS_AUDIT=True --TURBOVEC_MIGRATE=True --TURBOVEC_OVERWRITE=True --TURBOVEC_AUDIT=True --SPLADE_MIGRATE=True --SPLADE_OVERWRITE=True --GRAPH_SYNC=True --GRAPH_PRUNE=True
```

Remove SPLADE or graph flags if those stages are not configured. Do not run a full graph sync against an older LLM graph until the NLP compatibility issues below are fixed and a separate test graph has been verified.

## QnA test

After building the required indexes, use [`rag/test.py`](rag/test.py) to ask questions:

```shell
python rag/test.py --config rag/config_effective.yaml --question "What materials are needed to ascend Zhongli?"
```

### QnA arguments

| Argument | Default | Function |
| --- | --- | --- |
| `--question` | Required | Question to retrieve and answer |
| `--config` | `rag/config.yaml` | YAML configuration read directly |
| `--retriever` | `hybrid` | Retrieval method |
| `--direct_top_k` | 12 | Requested direct-context retrieval depth |
| `--broad_top_k` | 60 | Requested broad-context retrieval depth |
| `--summarize_batch_size` | 8 | Batch size for broad-context summarization |
| `--backend` | None | Embedding backend override: `ollama`, `llamacpp`, `llama.cpp` |

The answer generator is controlled separately by `runtime.qa_provider`. For HQ-PEFT retrieval, configure the provider in YAML and omit `--backend`.

### Available retrievers

| Retriever | Retrieval channels |
| --- | --- |
| `sqlite` | Dense search directly from SQLite |
| `faiss` | FAISS dense similarity search |
| `bm25` | SQLite FTS5 lexical search |
| `turbovec` | Quantized dense search |
| `splade` | Learned sparse search |
| `graph` | Neo4j entity and graph retrieval |
| `hybrid` | FAISS + BM25 |
| `hybrid_hyde` | FAISS + BM25 + HyDE |
| `hybrid_turbovec` | TurboVec + BM25 |
| `hybrid_faiss_turbovec` | FAISS + TurboVec + BM25 |
| `hybrid_splade` | FAISS + BM25 + SPLADE |
| `hybrid_hyde_turbovec` | FAISS + BM25 + HyDE + TurboVec |
| `hybrid_splade_turbovec` | FAISS + BM25 + SPLADE + TurboVec |
| `hybrid_hyde_splade_turbovec` | FAISS + BM25 + HyDE + SPLADE + TurboVec |
| `hybrid_graph` | FAISS + BM25 + graph |
| `hybrid_all` | FAISS + BM25 + TurboVec + SPLADE + HyDE + graph |

HyDE generates a hypothetical document to improve retrieval; it is not itself a factual source. Some channels can be disabled or used conditionally through configuration. A hybrid name does not guarantee that all its components have been built or activated.

The parser also lists `hyde` as a standalone choice, but the current retrieval dispatcher does not implement a standalone `hyde` branch. Use `hybrid_hyde` instead. Other internal fusion names are not exposed by this CLI.

Examples:

```shell
python rag/test.py --config rag/config_effective.yaml --retriever bm25 --question "Where is Windrise?"
python rag/test.py --config rag/config_effective.yaml --retriever hybrid --direct_top_k 20 --question "What is Zhongli's signature weapon?"
python rag/test.py --config rag/config_effective.yaml --retriever hybrid_graph --question "Who created Albedo?"
```

The last example requires a populated compatible Neo4j graph and `neo4j.enabled: true`.

### Retrieval settings

The QnA pipeline supports query decomposition, LLM query expansion, multi-hop retrieval, adaptive HyDE, reciprocal rank fusion, cross-encoder or feature reranking, context expansion, parent-child retrieval, cache, and optional unsupported-claim detection/repair. These are configuration-controlled features; do not assume they are enabled for all profiles.

Cross-encoder and SPLADE models are loaded through the corresponding Python model libraries, not Ollama or llama.cpp GGUF files.

When changing the corpus, index, or model, invalidate outdated retrieval caches as appropriate. For research, disable the cache when measuring uncached retrieval latency.

## NLP knowledge graph

The graph pipeline builds an evidence-linked knowledge graph from the canonical SQLite corpus without calling a generative LLM. It uses spaCy dictionary matching, lexical patterns, optional dependency parsing, and ontology constraints. Answer generation and other QnA stages may still use an LLM.

### Neo4j installation

Install a compatible Neo4j 5.x server (5.23 or later for the scoped `CALL (...)` syntax used by the graph writer). The Python `neo4j` package is only the client and does not install a database server.

Use the [Neo4j installation guide](https://neo4j.com/docs/operations-manual/current/installation/) or a local Docker instance, for example:

```shell
docker run --name genshin-neo4j -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 -e NEO4J_AUTH=neo4j/REPLACE_WITH_STRONG_PASSWORD -v genshin_neo4j_data:/data -d neo4j:5.26
```

Replace the example password before running the command. Start an existing container with `docker start genshin-neo4j`. Open Neo4j Browser at `http://localhost:7474`.

Copy [`.env.example`](.env.example) to `.env` in the repository root and set the credentials:

```dotenv
NEO4J_PASSWORD=REPLACE_WITH_STRONG_PASSWORD
NEO4J_USER=neo4j
NEO4J_URI=neo4j://localhost:7687
NEO4J_DATABASE=neo4j
```

Do not commit `.env` or publish real credentials. `main.py` loads this file; `test.py` does not explicitly load it. Export the Neo4j variables in the QnA terminal if using graph retrieval.

### NLP dependencies

For the default hybrid NLP mode:

```shell
python -m spacy download en_core_web_sm
python -m spacy validate
```

Optional transformer-based spaCy:

```shell
python -m pip install "spacy[transformers]"
python -m spacy download en_core_web_trf
```

The transformer package must be compatible with your installed spaCy version. `en_core_web_trf` is a trained NLP pipeline, unlike a raw RoBERTa checkpoint. Raw Hugging Face model IDs such as `FacebookAI/roberta-large` cannot simply be passed to `spacy.load()`. The graph module does not require an Ollama extraction model.

### Graph configuration

Merge into the effective main configuration:

```yaml
neo4j:
  enabled: true
  uri: neo4j://localhost:7687
  user: neo4j
  database: neo4j
  password_env: NEO4J_PASSWORD
  source: genshin_wiki
  sync_batch_size: 500
  extraction_method: hybrid_nlp
  min_relation_confidence: 0.90

  nlp:
    model: en_core_web_sm
    device: cpu
    batch_size: 128
    workers: 1

  entity_catalog:
    auto_build: true
    seed_path: entities.yaml
    path: entities.generated.yaml
    audit_path: entities.audit.jsonl

  prefilter:
    enabled: false
    min_score: 2

  candidate_k: 200
  max_hops: 2
  rrf_weight: 0.75
  exact_entity_boost: 2.0
```

The supplied Pi and HPC profiles disable Neo4j. Override that in the selected profile if graph synchronization is intended. `source` is currently effectively fixed to `genshin_wiki` by the builder's SQL and pruning queries. `--GRAPH_PRUNE` is the actual pruning control passed by `main.py`.

| Extraction method | Description |
| --- | --- |
| `symbolic` | Blank English tokenizer/sentencizer, catalog matching and lexical rules; no trained parser |
| `hybrid_nlp` | spaCy trained parser plus catalog matching, lexical and dependency rules |

For transformer experimentation, change `nlp.model` to `en_core_web_trf` after applying the nested configuration fix. Start with `workers: 1` and a smaller batch, such as 8 or 16, especially on GPU. spaCy GPU support requires the appropriate additional installation.

The ontology is extensive, but the currently implemented extraction rules cover only `CREATED`, `MEMBER_OF`, `SIBLING_OF`, `LOCATED_IN`, `RESIDES_IN`, `USES_ELEMENT`, and `USES_WEAPON_TYPE`. Dependency extraction currently focuses on simple active/passive creation sentences. A rule score of 1.0 is not a calibrated probability. Complex relations, implicit references, and coreference resolution are not yet supported.

### Automatic entity catalog

The catalog builder is a module called by `main.py`, not a standalone script. When `--GRAPH_SYNC=True` and `entity_catalog.auto_build: true`, it reads the first active chunk of each active Genshin Wiki document and looks for explicit title/lead definitions.

| File | Purpose |
| --- | --- |
| `rag/graph/entities.yaml` | Manually verified seed names, entity types, aliases |
| `rag/graph/entities.generated.yaml` | Merged catalog loaded by the extractor |
| `rag/graph/entities.audit.jsonl` | Candidate classifications, evidence and review status |

All relative catalog paths are resolved from `rag/graph/` after the path fix above. Absolute paths can be used for catalogs stored outside the repository.

Seed format:

```yaml
entities:
  - name: Venti
    type: character
    aliases:
      - Barbatos

  - name: Anemo
    type: element
    aliases: []
```

Seed canonical names and aliases take precedence. Duplicate candidate keys, subpages, ambiguous and unclassified titles are recorded for review instead of automatically becoming new entities. The generated catalog is sorted by canonical key. Matching is case-sensitive; exact alias collisions are rejected. Automated category, redirect and infobox extraction is not yet implemented. The starter catalog and lead definitions do not guarantee full entity coverage.

For reproducible experiments, save a copy of the generated catalog and set `auto_build: false` with `path` pointing to the frozen file. Do not overwrite the seed with generated data.

### Graph synchronization

After crawling a corpus and applying the graph compatibility fixes, run a limited test against a separate Neo4j instance:

```shell
python rag/main.py --PROFILE=default --DB_CRAWL=False --DB_REPAIR=False --DB_AUDIT=False --GRAPH_SYNC=True --GRAPH_FORCE=True --GRAPH_PRUNE=False --GRAPH_LIMIT=100
```

A graph-only run bypasses embedding workspace preparation. The graph uses the canonical corpus database rather than a model-specific copy. The catalog is generated from the entire eligible corpus even when `GRAPH_LIMIT` is set.

After verifying the limited graph:

```shell
python rag/main.py --PROFILE=default --DB_CRAWL=False --DB_REPAIR=False --DB_AUDIT=False --GRAPH_SYNC=True --GRAPH_FORCE=False --GRAPH_PRUNE=True
```

The graph builder checks content hashes and extractor signatures, runs NLP in batches, and synchronizes each changed chunk individually. Changes to rules, model metadata or catalog invalidate the previous extraction signature. `GRAPH_FORCE` is not required for normal incremental updates. A partial run or failure is not a complete graph release.

Do not mix the old LLM-generated graph with new NLP-derived nodes in an active production database. Use a dedicated database/instance for the same corpus lineage and extraction version; chunk IDs must correspond to the SQLite corpus used for QnA. Keep the prefilter disabled if entity mentions are needed: the enabled prefilter can remove ineligible chunks even when stale pruning is disabled.

### Graph schema and verification

The graph contains `Document`, `Chunk`, and `Entity` nodes. `HAS_CHUNK` connects documents to chunks; `MENTIONED_IN` connects entities to evidence chunks; `RELATION` connects canonical entities with relation type and evidence properties.

In Neo4j Browser:

```cypher
MATCH (n)
RETURN labels(n) AS label, count(n) AS total
```

```cypher
MATCH (a:Entity)-[r:RELATION]->(b:Entity)
RETURN a.name AS source, r.relation_type AS relation,
       b.name AS target, r.rule_id AS rule, r.evidence_text AS evidence
LIMIT 50
```

```cypher
MATCH ()-[r:RELATION]->()
RETURN r.relation_type AS type, count(r) AS total
ORDER BY total DESC
```

If there are entity nodes but no factual relationships, check the extractor's `type` field, catalog coverage, relationship rules and actual evidence sentences. A log showing extracted candidates does not prove those candidates were persisted.

Batched Neo4j transactions, automatic alias enrichment, graph clustering and graph-specific benchmark suites are future work.

## Custom HQ-PEFT embedding support

This repository includes custom retriever architectures in [`fine_tune/custom_peft/`](fine_tune/custom_peft/). Classical LoRA/DVoRA and hybrid quantum variants can be loaded from compatible exported retriever checkpoints. The embedding provider is independent of the answer-generation provider; Ollama can still generate the final response.

### Model setup

Install the compatible scientific/quantum dependencies from `environment.yml`, and ensure `safetensors` is available. For a venv, the HQ workflow also requires PyTorch, Transformers, PennyLane and the relevant quantum simulator dependencies. The actual versions must match the exported checkpoint's architecture.

The repository does not contain trained model weights or a complete training/export notebook. Obtain a compatible export separately.

Example export directory:

```text
<STORAGE_ROOT>/data/models/hq_lora_pooled_seed_42/
├── quantum_config.json
├── adapter.safetensors
├── model.safetensors          # If a full checkpoint was exported
└── tokenizer files            # If included in the export
```

The metadata and selected weights must agree. For adapter exports, the matching pretrained base encoder must also be available. Do not use an ordinary causal-LM PEFT adapter as a custom HQ retriever export.

Example configuration (base or effective YAML and relevant profile):

```yaml
runtime:
  embedding_provider: quantum_peft
  qa_provider: ollama
  faiss_expected_model: runtime
  faiss_model_mismatch: error

quantum_peft:
  model_dir: data/models/hq_lora_pooled_seed_42
  model_id: genshin-hq-lora-ideal-seed42
  weights_kind: adapter
  max_length: 256
  query_max_length: 80
  document_max_length: 320
  include_document_title: true
  auto_prepare: true
  device: auto
  batch_size: 8

embedding_workspace:
  enabled: true
  snapshot_mode: full
  build_turbovec: false
```

The loader reads `weights_kind` (plural), with `auto`, `adapter`, or `full`. The supplied base YAML currently uses `weight_kind` (singular); correct it if you want an explicit choice. Relative model directories are resolved from the storage root. Give each independent checkpoint a distinct model ID.

If using the desktop profile, its `quantum_peft.device: cuda` and `auto_prepare: false` override the base values; adjust them for the intended execution. The supplied CPU PyTorch environment cannot satisfy an explicit CUDA request.

### Embedding-only execution

Use a previously built canonical corpus, not an empty database. The embedding-only flag works for Ollama, llama.cpp and HQ-PEFT and creates a separate model-specific workspace.

Example:

```shell
python rag/main.py --PROFILE=default --EMBED_ONLY=True --BACKEND=quantum_peft
```

Configure the actual model directory and ID before running. For HPC with the supplied profile:

```shell
export RAG_HQ_MODEL_DIR=data/models/hq_lora_pooled_seed_42
export RAG_HQ_MODEL_ID=genshin-hq-lora-ideal-seed42
python rag/main.py --PROFILE=hpc --EMBED_ONLY=True
```

For an alternate Ollama embedding model, configure the model tag and use:

```shell
python rag/main.py --PROFILE=default --EMBED_ONLY=True --BACKEND=ollama
```

`EMBED_ONLY` copies the corpus into a workspace, removes incompatible embeddings from that copy only, and generates missing embeddings in batches. It returns without building FAISS or TurboVec. Reusing the same workspace can resume missing-vector generation. A changed source fingerprint or model identity can select a different workspace.

### Workspace and index construction

The workspace is stored under `<STORAGE_ROOT>/data/embedding_workspaces/<digest>/`. Normal activation with `embedding_workspace.enabled: true` or HQ `auto_prepare: true` prepares the snapshot and builds FAISS, with optional TurboVec. It writes `ready.json` after index construction.

Use `snapshot_mode: full` for normal QnA; `minimal` creates a reduced schema suited to dense embedding/benchmark use and lacks some lexical and document-context tables.

Keep the same effective model and workspace configuration for embedding and query inference. For example, write the effective HQ configuration to `rag/config_effective.yaml`, then:

```shell
python rag/test.py --config rag/config_effective.yaml --retriever faiss --question "Who created Albedo?"
```

Workspace activation in QnA may build embeddings and indexes on the first invocation. It is not just a lightweight model load.

> [!WARNING]
> `main.py` resolves a local `db_path` before workspace activation, whereas index builders resolve the updated configuration. Some normal non-graph stages can therefore use the canonical database rather than the workspace. Until this is refactored, use the dedicated `EMBED_ONLY` workflow and workspace-aware QnA activation, avoid crawling/repairing during experimental runs, and verify the logged database and index paths. Do not mix embeddings of different models in one SQLite embeddings table.

For HPC, stage the corpus, model weights and Python environment before compute jobs, especially on nodes without internet access. Use separate workspaces for independent seeds. Do not share a writable SQLite database between machines or concurrent writers on a network filesystem.

## Kaggle embedding support

Since local devices may have limited computing power, this project supports exporting chunks to Kaggle to compute dense embeddings with a larger model. The base Kaggle model is `Snowflake/snowflake-arctic-embed-l-v2.0`.

### Kaggle setup

Create an API credential in your [Kaggle account settings](https://www.kaggle.com/settings), and configure it using the installed Kaggle CLI's supported authentication method. For legacy credentials, place `kaggle.json` under `~/.kaggle/` (Windows: `%USERPROFILE%\.kaggle\`) and restrict access to the file.

```shell
kaggle --version
```

Change `kaggle.dataset_slug` and `kaggle.kernel_slug` to your own dataset and notebook. The provided values refer to the project's original author account. A compatible Kaggle notebook is required separately; the archive does not include its notebook or output data.

Ensure the base `rag/config.yaml` resolves the same canonical database as the main pipeline; Kaggle tools do not automatically use `--PROFILE`.

### Export and upload

```shell
python kaggle_tools/extract_chunks.py
```

This produces `rag/chunks_kaggle/chunks.jsonl`, containing active chunk text, IDs, titles, source URLs and weighting metadata.

```shell
python kaggle_tools/upload.py --dataset-slug YOUR_USERNAME/genshin-rag-chunks --dataset-title "Genshin RAG Chunks" --no_trigger
```

Remove `--no_trigger` only after configuring a compatible notebook to trigger. The dataset is private by default; use `--public` only if redistribution is permitted.

| Upload argument | Default / purpose |
| --- | --- |
| `--config` | `rag/config.yaml` |
| `--dataset-slug` | Configured dataset slug |
| `--dataset-title` | `Genshin RAG Chunks` |
| `--chunks-file` | `rag/chunks_kaggle/chunks.jsonl` |
| `--work-dir` | `rag/chunks_kaggle/dataset_upload` |
| `--public` | Off; publish dataset |
| `--no_trigger` | Off; skip notebook trigger when supplied |
| `--gpu-type` | Configuration/default GPU selection |

`extract_chunks.py` has no CLI arguments in this revision.

### Pull Kaggle results

The compatible notebook should produce `index.faiss`, `ids.npy`, and `meta.json` for FAISS replacement, and `chunk_ids.npy` and `vectors.npy` if importing dense vectors into SQLite.

Example (after backing up the local corpus and indexes):

```shell
python kaggle_tools/pull.py --kernel-slug YOUR_USERNAME/genshin-rag-embeddings --wait --replace-faiss --import-embeddings
```

| Pull argument | Default / purpose |
| --- | --- |
| `--config` | `rag/config.yaml` |
| `--kernel-slug` | Configured notebook slug |
| `--work-dir` | `rag/kaggle_results/output` |
| `--wait` | Wait for notebook completion |
| `--poll-interval` | 300 seconds |
| `--kernel-timeout` | 18000 seconds |
| `--replace-faiss` | Replace the local FAISS bundle |
| `--import-embeddings` | Import vectors and IDs into SQLite |
| `--embedding-batch-size` | 2000 |
| `--clean-work-dir` | Delete the download directory before pulling |
| `--no-pull` | Use previously downloaded files |

The last five switches without values are optional `store_true` flags except `--embedding-batch-size`, which takes an integer.

Do not import results from a different corpus snapshot or model into an existing mixed-model database. The query encoder must be compatible with the imported vectors (including the base model, tokenizer/prompt behavior and dimensions). Merely setting `faiss_expected_model: kaggle` does not make a different local model compatible. Use a separate corpus copy and audit the imported index before retrieval.

## Parameter Efficient Fine-Tuning (PEFT)

The repository includes dataset creation, dataset validation, train/validation splitting, causal-LM PEFT training, LambdaMART reranking, custom quantum retriever modules, and dense retrieval benchmark code.

These research utilities are separate from normal corpus/graph synchronization. They are experimental and may need additional dependencies and integration fixes.

### Dataset creation

Before generating training data, finish corpus preparation, configure a working embedding and generation backend, and build the indexes required by `dataset_creation.retriever` (base: `hybrid_all`). For a simple test, change that setting to `hybrid` and disable optional graph/SPLADE/HyDE/multi-hop components you have not configured.

The generator uses Ollama for question drafting and validation. Set `draft_model`, `answer_model`, and `validator_model` in `dataset_creation` to installed, appropriate model tags. The base configuration refers to `qwen3.8:27b`. `--model` is not a provider name; explicit per-stage YAML model settings can take precedence in SFT generation.

Example:

```shell
python fine_tune/dataset_creation.py --config rag/config_effective.yaml --mode sft --limit 10 --qa-per-chunk 1 --seed 102 --sources "genshin_wiki,kqm_tcl,kqm_news,genshin_gg,game8"
```

The default output directory is `rag/data/training`, with configurable file paths. `append: false` in the base configuration means an ordinary run can replace previous outputs; use a new output directory or back up previous files.

| Argument | Default / description |
| --- | --- |
| `--config` | `rag/config.yaml` |
| `--mode` | `sft`; also `generate-test`, `benchmark` |
| `--db` | YAML-resolved database override for SFT only |
| `--out` | Output file/path; mode-dependent |
| `--ollama-url` | Override configured Ollama URL |
| `--model` | Model tag; default resolved from configuration |
| `--limit` | Configured candidate chunk limit (or target test questions in test mode) |
| `--qa-per-chunk` | Configured number of draft QAs per chunk |
| `--min-chars`, `--max-chars` | Candidate text length filters |
| `--seed` | Sampling seed |
| `--sources` | Comma-separated source names |
| `--sleep` | Delay setting in seconds |
| `--backend` | Retrieval embedding backend override |
| `--make-negatives`, `--no-make-negatives` | Enable/disable negative generation |
| `--retrieval-pairs-out` | Retrieval pairs output file |
| `--double-negative-out` | Double-negative pairs output file |
| `--sft-negative-out` | Negative answerability output file |
| `--hard-negatives`, `--easy-negatives` | Number of negatives of each type |
| `--negative-pool-size` | Candidate negative pool size |
| `--negative-text-chars` | Negative text length limit |
| `--append`, `--no-append` | Append or replace dataset output |
| `--flush-every` | Number of records between flushes |

Unless a default is stated above, the CLI defaults to `None` and resolves values from YAML or code fallbacks. Benchmark-only options are documented below.

The generated files include:

| File | Purpose |
| --- | --- |
| `genshin_rag_sft_candidates.jsonl` | Candidate supervised fine-tuning examples |
| `genshin_retrieval_pairs.jsonl` | Queries, positive documents and negatives |
| `genshin_double_negative_pairs.jsonl` | Double-negative retrieval training examples |
| `genshin_sft_negative_answerability.jsonl` | Examples intended for negative-answerability training/evaluation |
| `genshin_rejected.jsonl` | Rejected examples for audit, not training data |

Candidate records are not automatically validated training ground truth. Review their evidence and labels before training.

### Combine existing datasets

To combine dataset shards from a local directory:

```shell
python fine_tune/combine_hf_dataset.py --local-dir fine_tune/data/shards --out-dir fine_tune/data/combined
```

Alternatively use `--hf-repo OWNER/DATASET` instead of `--local-dir`. The default Hub repo is `totmalone/Genshin-Impact-SFT`; verify dataset access and usage terms independently.

Options: `--revision` (main), `--download-dir`, `--out-dir`, `--token`, `--no-dedup`, `--strict`, and `--log-level` (INFO). Use a cached Hub login or `HF_TOKEN` rather than exposing a token in shell history. The tool combines supported JSON/JSONL/Parquet and archive inputs into the five dataset categories.

### Dataset validation pipeline

The validation pipeline is separate from the internet blind validation stage. It performs structural audit, creates a validation manifest, runs duplicate and semantic checks, and can finalize cleaned outputs.

Use `--data-dir` pointing to the actual directory containing your dataset files (the base generation and validation directories differ).

```shell
python fine_tune/validate_pipeline.py --config rag/config.yaml --data-dir rag/data/training --mode audit
python fine_tune/validate_pipeline.py --config rag/config.yaml --data-dir rag/data/training --mode calibrate
python fine_tune/validate_pipeline.py --config rag/config.yaml --data-dir rag/data/training --mode full
```

| Mode | Function |
| --- | --- |
| `audit` | Structural checks and validation manifest only |
| `calibrate` | Sampled duplicate and semantic checks |
| `full` | Larger semantic validation and optional finalization |

`--no-finalize` skips the finalization step. The current full mode processes high/medium risk buckets and a bounded low-risk sample by default; it does not automatically validate the critical bucket. Inspect the risk coverage and do not call the resulting dataset fully validated without verifying the remaining records.

Individual existing tools:

| Script | Arguments |
| --- | --- |
| `audit_dataset.py` | `--config`, `--data-dir`, `--out-dir`, repeatable `--unavailable-source` |
| `build_validation_manifest.py` | `--data-dir` (required), `--out`, repeatable `--unavailable-source` |
| `validate_duplicate.py` | `--manifest`, `--out` (required), `--limit` (0), `--seed` (42) |
| `semantic_validation.py` | `--data-dir` (required), `--risk` (`critical`, `high`, `medium`, `low`, `all`), `--limit` (0), `--shuffle`, `--seed` (42), `--out` |
| `finalize_dataset.py` | `--data-dir`, `--semantic`, `--manifest`, `--duplicate`, `--out-dir`, `--auto-repair-assistant` / `--no-auto-repair-assistant`, `--allow-unavailable-source` / `--no-allow-unavailable-source` |

The current `validate_pipeline.py` orchestrates those existing research scripts through subprocesses. Some validators load base configuration independently. Review their model/server settings before running, and use a fresh audit directory for changed input datasets to avoid resuming stale decisions.

Output includes the audit report, validation manifest, duplicate and semantic decisions under `audit/`, and finalized clean, review, repair, quarantine, unvalidated and retrieval partitions under `clean/` when finalization runs. Keep the review and quarantine records separate from training examples.

### Split training and validation data

For example, after inspecting the finalized SFT dataset:

```shell
python fine_tune/split_train_validation.py --config rag/config.yaml --src rag/data/training/clean/genshin_sft_clean.jsonl --train-out rag/data/training/genshin_lora_train.jsonl --val-out rag/data/training/genshin_lora_val.jsonl --val-ratio 0.05 --seed 1337 --mode lora
```

Arguments: `--config`, `--src`, `--train-out`, `--val-out`, `--val-ratio`, `--seed`, `--mode`, `--enabled` / `--no-enabled`. Explicit paths are recommended; verify path resolution and actual output location. For formal retrieval evaluation, hold out entire documents and overlapping/near-duplicate passages; do not assume a random SFT split guarantees document-level independence.

### Train PEFT adapters

The causal-LM training entry point uses Transformers, PEFT, TRL and bitsandbytes. Install compatible versions in a separate training environment as appropriate:

```shell
python -m pip install peft trl bitsandbytes
```

Some modes require GPU-specific support, quantization dependencies or particular PEFT versions. The configured base model is `meta-llama/Llama-3.2-3B-Instruct`; obtain access and authenticate with Hugging Face before training.

The source includes LoRA, QLoRA, DoRA, QDoRA, VeRA, IA3, AdaLoRA, PVeRA, LoHa, LoKr, RandLoRA, OFT, BOFT, LoRA+, X-LoRA, and custom DVoRA/BoRA handling. The configuration and actual target modules must match the base model.

> [!NOTE]
> The current `utils_peft.py` has a path-helper integration error: `resolve_template_path()` calls `format_template_path(..., method=...)`, although that helper takes `mode`, and calls `resolve_path()` with two rather than three arguments. Before training, replace its body with:
>
> ```python
> return resolve_path(
>     Path(__file__).resolve().parents[1],
>     format_template_path(value, mode=method),
>     cfg,
> )
> ```
>
> This corrects the argument mismatch; the training stack and output paths still need an end-to-end test.

Use module invocation because `train_peft.py` uses package-relative imports:

```shell
python -m fine_tune.train_peft --config rag/config_effective.yaml --mode lora --base-model meta-llama/Llama-3.2-3B-Instruct --train-file /absolute/path/genshin_lora_train.jsonl --val-file /absolute/path/genshin_lora_val.jsonl --output-dir /absolute/path/adapters/genshin_lora
```

Replace paths with actual files. Supported CLI arguments are the six shown above; defaults come from `peft` in YAML apart from `--config`, which defaults to `rag/config.yaml`. Control epochs, learning rate, batch size, gradient accumulation, precision, quantization, target modules and adapter rank through that section.

This entry point trains a causal language model; it is not the HQ-PEFT retriever training/export pipeline. HQ retriever experiments require compatible separately trained exports.

### LambdaMART retrieval reranker

The project includes a LightGBM LambdaMART trainer and an optional retrieval feature fusion module. Set `lambdamart.training_pairs` to the actual validated retrieval pairs and `lambdamart.model_path` to the desired model file. Configure the retrieval channels used by `dataset_creation` first.

```shell
python fine_tune/train_lambdamart.py
```

This script reads `rag/config.yaml` directly and has no CLI arguments. It generates ranking features using the configured retriever and saves the LightGBM model. Enable `lambdamart.enabled` for QnA only after training and evaluating the saved model. Keep independent held-out evaluation data.

## Retrieval benchmarks

The current `fine_tune/dataset_creation.py` includes two additional modes for constructing a fixed test set and comparing dense retrievers. This is not a complete end-to-end answer faithfulness or graph extraction benchmark.

### Generate a fixed retrieval test set

Set `retrieval_test_creation` in the effective YAML and configure the Ollama draft and validator models. Supply all original training and validation datasets to exclude overlapping test documents.

```shell
python fine_tune/dataset_creation.py --config rag/config_effective.yaml --mode generate-test --out fine_tune/data/test/retrieval_test.jsonl --limit 100 --candidate-limit 1000 --seed 7027 --exclude-dataset rag/data/training/genshin_retrieval_pairs.jsonl rag/data/training/genshin_lora_val.jsonl
```

The above is an example; replace the exclusion list with all datasets used in your actual experiment. The output file must not already exist. The test generator records a corpus fingerprint for later verification.

### Benchmark the baseline

```shell
python fine_tune/dataset_creation.py --config rag/config_effective.yaml --mode benchmark --benchmark fine_tune/data/test/retrieval_test.jsonl --out fine_tune/results/baseline --baseline-only --top-k 100
```

### Benchmark exported HQ-PEFT models

```shell
python fine_tune/dataset_creation.py --config rag/config_effective.yaml --mode benchmark --benchmark fine_tune/data/test/retrieval_test.jsonl --models /absolute/path/exported-models --out fine_tune/results/seed42 --seed 42 --include-baseline --top-k 100
```

The benchmark requires a matching corpus fingerprint, discovers compatible exported model directories recursively, selects one seed per invocation, and excludes noisy fake-device exports, reconstructed frozen adapters and exports without adapter weights. The summary is written to `benchmark_summary.csv`; use a new output directory for each experiment.

| Additional argument | Function |
| --- | --- |
| `--benchmark` | Fixed test JSONL for benchmark mode |
| `--models` | Root directory containing exported retrievers |
| `--exclude-dataset` | One or more dataset paths for test generation |
| `--candidate-limit` | Maximum candidate chunks for test generation |
| `--top-k` | Retrieval cutoff; default 100 |
| `--limit-queries` | Benchmark first N test queries; default 0 (all) |
| `--select` | One or more adapter-mode names to include |
| `--baseline-only` | Evaluate Ollama baseline only |
| `--include-baseline` | Include baseline alongside exports |

`--baseline-only` and `--include-baseline` are mutually exclusive. Configure the corpus through YAML; `--db` is rejected in `generate-test` and `benchmark` modes.

For research, freeze the corpus, query set, embedding preprocessing and catalog. Compare independent seeds separately and report aggregate metrics across matched runs. A larger encoder or graph is not necessarily more accurate without measured evidence.

## Internet blind validation

To independently verify generated dataset candidates against external sources, the repository includes a SearXNG-based blind validation pipeline. This is optional and separate from the NLP graph builder.

### SearXNG setup

Install [SearXNG](https://github.com/searxng/searxng) using its [installation guide](https://docs.searxng.org/admin/installation.html). A Linux or container-based installation is preferred; native Windows source installation may encounter Unix-only dependencies.

The supplied [`external/searxng/settings.example.yml`](external/searxng/settings.example.yml) enables JSON output, binds to localhost on port 8888, and disables the limiter and public instance mode for local use. Copy it to `external/searxng/settings.yml`, replace `server.secret_key` with a random secret, and configure the running server to use the file.

Generate a random secret:

```shell
python -c "import secrets; print(secrets.token_hex(32))"
```

The repository also provides `external/searxng/extract_safe.py` for extracting a downloaded SearXNG source ZIP. For example, in PowerShell:

```powershell
python .\external\searxng\extract_safe.py "$env:USERPROFILE\Downloads\searxng-master.zip" ".\external\searxng\runtime"
```

This helper only extracts the archive; it does not install or start SearXNG. Follow the upstream setup for the extracted version.

Verify JSON search:

```shell
curl "http://127.0.0.1:8888/search?q=Genshin%20Impact%20Zhongli&format=json"
```

PowerShell:

```powershell
Invoke-RestMethod "http://127.0.0.1:8888/search?q=Genshin%20Impact%20Zhongli&format=json"
```

### Run blind verification

Configure the `internet_validation` section of the base YAML:

```yaml
internet_validation:
  enabled: true
  searxng_url: http://localhost:8888
  ollama_url: http://localhost:11434
  ollama_model: YOUR_INSTALLED_VALIDATOR_MODEL
  limit: 10
  sft_dataset_path: rag/data/training/genshin_rag_sft_candidates.jsonl
  retrieval_dataset_path: rag/data/training/genshin_retrieval_pairs.jsonl
  validation_output_path: fine_tune/internet_validation/output/validation_results.jsonl
```

Start SearXNG and Ollama in separate processes, then:

```shell
python fine_tune/internet_validation/validate_dataset.py
```

This script reads YAML directly and has no CLI flags. Search results are subject to the project's source policy; unavailable sources, missing evidence, and validator errors should not be treated as factual confirmation.

Apply the validation results to an SFT dataset using a separate output:

```shell
python fine_tune/internet_validation/apply_validation.py --sft rag/data/training/genshin_rag_sft_candidates.jsonl --validation fine_tune/internet_validation/output/validation_results.jsonl --out rag/data/training/genshin_sft_internet_validated.jsonl
```

The three arguments are required. Review the validation decisions before using the filtered dataset.

## One-for-all script

This project provides [`run_pipeline.sh`](run_pipeline.sh) for Linux/Bash automation and cron jobs. It currently runs crawling, repair, audit, FAISS/TurboVec migration, FTS5 and parent synchronization, attempts SQLite and Neo4j backups, exports chunks, uploads them to Kaggle, and runs a QnA test.

Graph synchronization, SPLADE migration and Kaggle result pulling are commented out in the supplied script. Review it before enabling these stages.

> [!WARNING]
> The script has its own `PRIMARY_ROOT`, `PRIMARY_MOUNT`, `SECONDARY_ROOT` variables and a hardcoded Kaggle dataset slug (`AFOEK88/genshin-rag-chunks`). Align these paths with the Python configuration and replace the dataset slug with your own before running it. It can upload corpus text externally and attempt to stop/restart Neo4j for an offline dump. Use the individual `main.py` commands for a local-only setup.

Activate the Conda environment or create the repository `.venv` first:

```shell
conda activate rag
bash run_pipeline.sh
```

| Mode | Function |
| --- | --- |
| `run` (default) | Execute scheduled pipeline |
| `clean_logs` | Delete/recreate log directory |
| `clean_exports` | Delete/recreate export directory |
| `nuke`, `clean_all` | Destructive removal of configured data, local training/Kaggle data and logs, then run again; requires `NUKE_CONFIRM=1` |

Do not use the destructive modes for routine maintenance. Back up the corpus, models, indexes and training data first. `CRON_MODE=1` enables a PID-file overlap check; it is not a distributed lock.

### Cron job example

After testing the script manually, with a valid `.venv` in the repository (or a wrapper that activates Conda), create the log directory:

```shell
mkdir -p rag/logs
crontab -e
```

Example, running at 03:00 on the 5th and 20th day of every month:

```cron
0 3 5,20 * * CRON_MODE=1 /home/YOUR_USERNAME/Documents/Genshin-Wiki-RAG-Ollama/run_pipeline.sh >> /home/YOUR_USERNAME/Documents/Genshin-Wiki-RAG-Ollama/rag/logs/pipeline_run.log 2>&1
```

Make the script executable if necessary and replace the paths. Cron has a restricted environment, so configure storage/profile variables and credentials explicitly in a secure wrapper. Do not run multiple jobs that mutate the same corpus or graph.

## Troubleshooting

| Problem | Things to check |
| --- | --- |
| Missing `config_default.yaml` or `config_rpi5.yaml` | Fix the profile filename mismatch described above |
| Wrong database or empty corpus | `[PATH]`/`[DB]` logs, primary root availability, profile and effective YAML |
| `ModuleNotFoundError` | Active Python environment, missing optional dependency; use repository-root commands |
| FAISS DLL/import error | Remove conflicting builds or use a clean Conda environment |
| Ollama connection refused | Confirm server is running and the configured URL is reachable |
| Ollama model not found | Check `ollama list` and all enabled model overrides |
| CUDA unavailable | CPU PyTorch in supplied environment; install compatible GPU packages or choose CPU |
| Model identity/dimension mismatch | Match query encoder to stored embeddings and index; do not suppress the check |
| SQLite missing embeddings | Run repair with the correct original embedding provider or rebuild in a separate workspace |
| FTS5 missing or stale | Initialize/rebuild FTS and verify SQLite supports FTS5 |
| SPLADE disabled or missing | Enable it, install sparse model support and build index before retrieval |
| Missing spaCy model | `python -m spacy download en_core_web_sm` |
| Catalog output equals seed | Apply the nested catalog-path fix |
| Missing `nlp_pipeline.py` | Change the graph signature list to `nlp.py` |
| Graph sync creates mentions but no facts | Fix `relation`/`type` output mismatch; review actual rules/catalog |
| Neo4j authentication failure | Verify `.env` or exported password, URI and database |
| Graph sync skipped | `neo4j.enabled` is false in the selected profile |
| QnA selects unexpected model/profile | `test.py` reads YAML directly; use the effective YAML |
| PEFT path argument error | Apply the path-helper fix in the PEFT section |
| Benchmark corpus mismatch | Use the same immutable corpus used to create the fixed test set |

Useful database checks (substitute the resolved path):

```shell
sqlite3 /path/to/genshin_rag.db "PRAGMA integrity_check;"
sqlite3 /path/to/genshin_rag.db "SELECT source, COUNT(*) FROM docs WHERE COALESCE(status,1)=1 GROUP BY source;"
sqlite3 /path/to/genshin_rag.db "SELECT COUNT(*) FROM chunks WHERE is_active=1;"
sqlite3 /path/to/genshin_rag.db "SELECT dims, COUNT(*) FROM embeddings GROUP BY dims;"
```

Different embedding dimensions in one database are a warning sign. Identical dimensions alone do not prove model compatibility.

Keep the source corpus and indexes backed up before any overwrite, repair, import, or graph migration. When transferring a SQLite database between devices, stop writes and use a consistent SQLite backup/snapshot rather than copying only the live `.db` file while WAL writes are pending.

## To-do list
- [x] JSONL for Q/LoRA (Quantization Low-rank adaptation) or Q/DoRA (Quantization/Weight-Decomposed Low-Rank Adaptation) fine-tuning.
- [x] Use better generator model Llama3.2:8b, Qwen3.5:9b, Qwen 2.5:7b, Llama 3.1:8b, or Mistral 7b.
- [x] Add Vulkan and other accelerator support.
- [x] Llama.cpp support.
- [x] Use better embedding model mixebread-ai/mxbai-embed-large-v1, BAAI/bge-large-en-v1.5, and nomic-ai/nomic-embed-text-v1.5 [^1].
- [x] Embedding using Kaggle.
- [x] Adding cron jobs updates.
- [x] Pulling from sources.
- [x] Add multithreading support.
- [x] FAISS support.
- [x] FTS5/BM25 support.
- [x] Cross encoder support.
- [x] Context expand support.
- [x] Reranker support.
- [x] Dense similarity search.
- [x] Hybrid BM25 and FAISS reranker.
- [x] TurboVec reranked support. [^4]
- [x] Recency weighting. [^3]
- [x] Parent-child retriever.
- [x] Cache layer retriever.
- [x] Query decomposition.
- [x] Sub-query retrieval and fusion.
- [x] HyDE retrieval support.
- [ ] Multi-query retrieval.
- [x] Adaptive HyDE fallback.
- [ ] Adaptive retrieval routing.
- [x] SPLADE support. [^5]
- [ ] Graph entity retrieval. [^6]
- [ ] RAG-Fusion retrieval.
- [ ] Query complexity classification.
- [x] LLM query expansion.
- [ ] Retrieval confidence scoring.
- [ ] Corrective RAG support.
- [ ] Automatic retrieval retry/fallback.
- [x] Multi-hop query detection.
- [ ] Multi-hop retrieval benchmark
- [ ] Three-hop stopping policy
- [ ] ColBERT late-interaction retriever.
- [ ] ColBERT hybrid retrieval.
- [ ] Learned sparse retrieval.
- [ ] Learned-to-rank reranker.
- [x] LambdaMART feature fusion.
- [ ] Trained retrieval score calibration.
- [ ] Claim-level grounding verification.
- [x] Unsupported-claim detection.
- [ ] Answer regeneration on grounding failure.
- [ ] SearXNG query result validations. 
- [x] Native retrieval benchmark suite.
- [x] Recall@K, MRR@K, nDCG@K evaluation.
- [x] Retriever latency and memory benchmark.
- [ ] End-to-end RAG faithfulness evaluation.

## License

The project source code is provided under the [MIT License](LICENSE). Genshin Impact, game assets, and third-party source content remain subject to their respective owners' rights and licenses.

## Foot note
[^1]: It's get processed on Kaggle
[^2]: ARM architectures only
[^3]: Partial need more testing
[^4]: Beta version
[^5]: Utilized Scipy CSC Matrix based on sqlite3 embeddings
[^6]: Utilized Spacy for NLP entity matching