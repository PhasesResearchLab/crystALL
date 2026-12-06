# Installation

Installing `crystALL` on your machine can be done via the `PyPI` package repository, or by cloning from GitHub directly, following the instructions below. You can also effortlessly run it on the cloud [by clicking here to launch a pre-configured GitHub Codespaces environment](https://codespaces.new/PhasesResearchLab/crystALL?quickstart=1) with [tutorials](tutorials.md) ready to go.

While not required, it is recommended to first set up a virtual environment using `micromamba`, `miniconda`, or `venv`. This ensures that (a) one of the required versions of Python (3.11+) is used and (b) there are no dependency conflicts. 

It is recommended that your virtual environment be located on a drive with sufficient disk space, which is especially important when working on remote HPC clusters where storage space is often limited. 

<blockquote style="color:#000000; background:#ffffff; border-left:4px solid #7b53d7; padding-left:12px; margin-bottom: 20;">
<strong>crystALL</strong>'s full implementation and features consist of a lightweight Python package. However, the optional use of external calculator adapters (e.g., ALIGNN, MACE, ORB, MatterSim, etc.) to expand its functionalities may require significant disk space to download and store models, as some individual adapters exceed 2 GB each. Also, note that while <strong>crystALL</strong> does not require GPU-enabled systems, some adapters may benefit from or require a compatible GPU depending on the specific adapter's implementation.
</blockquote>

If you have Conda installed on your system (see [`micromamba` install instructions](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)), you can create a new environment using:

``` shell
micromamba create -n crystall python=3.12
micromamba activate crystall
```

Then install `crystALL` (regular)
``` shell
pip install crystall-search
```

or if you work with the source code directly, you can clone the GitHub repository and install it in editable mode:
``` shell
pip install -e .
```

**Note:** To run _certain functions_ within the `crystALL` framework, you may need to connect to (a) access-restricted MPDD endpoint ([Material-Property-Descriptor Database](https://mpdd.org)) or your local MongoDB instance with the data loaded and (b) OPTIMADE-compliant endpoints, which are all open and include MPDD data with minor delay, for remote crystal structure data.

##### Additional Install Notes

The `dgl` library is infrequently updated as of 2026 but still widely used for deep learning on graphs and required by `ALIGNN` models within the `crystALL` framework, which are currently tightly integrated (until `v0.6.0`, which is fully modularized, becomes live). If you are having trouble installing `torch` / `dgl` / `mpdd-alignn` on your system, the recommended approach is to:

1. Consider utilizing the [provided pre-configured GitHub Codespace](https://codespaces.new/PhasesResearchLab/crystALL?quickstart=1), which includes all `crystALL` dependencies and a local MongoDB instance you can populate with MPDD or any other database of your choice, to avoid installation issues on your local system

2. If you are using **Linux**, the recommended approach is to first install the required system dependencies via wheels directly from `pytorch.org` and then from `dgl.ai` with the following commands:

    ```shell
    pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.7.0+cpu" "torchvision==0.22.0+cpu" "torchdata==0.9.0"
    pip install --no-deps 'dgl==2.5.0' -f https://data.dgl.ai/wheels/torch-2.6/repo.html
    ```

3. If you are using **Windows** or **macOS**, the versions between `v0.3.x` and `v0.5.0` should install without major issues using standard `pip` commands, possibly with manual `pip install "dgl==2.2.0" -f https://data.dgl.ai/wheels/torch-2.3/repo.html` first; however, versions `v0.5.x` had to align with the latest releases of `torch`. 

4. If you need to install the latest version on **Windows** or **macOS**, consider doing so in environments like Windows Subsystem for Linux [`WSL`](https://learn.microsoft.com/en-us/windows/wsl/install), Linux VM, or [`Docker`](https://www.docker.com/get-started) to avoid compatibility issues.


<blockquote style="color:#000000; background:#ffffff; border-left:4px solid #3d7d40; padding-left:12px; margin-bottom: 20;">
<strong>HPC cluster users:</strong> When submitting a python script using <strong>crystALL</strong> (e.g., <code>your_crystall_script.py</code>) in a non-interactive job on a cluster, make sure that the conda installation path is included and activated in your job script. For instance:
<div style="margin-top: 1rem;"></div>

``` bash
CONDA_INSTALL_DIR="/absolute/path/of/your/conda/installation"
source "$CONDA_INSTALL_DIR/etc/profile.d/conda.sh"
conda activate crystall
python your_crystall_script.py
```

If using <strong>crystALL</strong>'s calculator adapters on GPU-enabled nodes:

- Ensure GPU is compatible with CUDA (see <a href="https://developer.nvidia.com/cuda-gpus" target="_blank">NVIDIA CUDA-enabled GPUs</a>) and load the appropriate CUDA-compatible drivers in your job submission script. E.g., `module load cuda/12.6.2`.
- Some of the calculator adapters have high VRAM requirements, so make sure that the GPU has enough VRAM. E.g., `> 32GB`.
</blockquote>
