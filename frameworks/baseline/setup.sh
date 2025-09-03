#!/usr/bin/env bash

# exit when any command fails
set -e

# Uncomment for debugging installation
# set -x

HERE=$(dirname "$0")
VERSION=${1:-"main"}
REPO=${2:-"https://github.com/TabArena/tabarena_benchmarking_examples.git"}
PKG=${3:-"tabarena"}

# creating local venv using automlbenchmark's system
. ${HERE}/../shared/setup.sh ${HERE} true

# Get Python version in the current venv
PYTHON_VERSION=$($PY -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
REQUIRED_PYTHON="3.11"

# Install uv in the base environment
$PIP install uv
UV="$PY -m uv"

# Create dedicated UV environment for TabArena
TABARENA_UV_DIR="${HERE}/.uv_venv"
$UV venv --python=${REQUIRED_PYTHON} --seed "${TABARENA_UV_DIR}"

# Activate the UV environment
source "${TABARENA_UV_DIR}/bin/activate"

# Clone framework repo
TARGET_DIR="${HERE}/lib/${PKG}"
rm -Rf ${TARGET_DIR}
git clone --depth 1 --branch ${VERSION} ${REPO} ${TARGET_DIR}

# Create external_libs and clone tabrepo
mkdir -p ${TARGET_DIR}/external_libs
cd ${TARGET_DIR}/external_libs
git clone --branch main https://github.com/autogluon/tabrepo.git

# Install tabrepo with uv using TabArena's recommended approach
GIT_LFS_SKIP_SMUDGE=1 $UV pip install -e "tabrepo[benchmark]"

# Install CPU-specific pytorch with uv
$UV pip install -U torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu

# Install AutoGluon from source
cd ${TARGET_DIR}/external_libs
git clone --branch master https://github.com/autogluon/autogluon
cd autogluon
./full_install.sh

# Install any additional requirements from TabArena
cd ${TARGET_DIR}
if [ -f "requirements.txt" ]; then
    $UV pip install -r requirements.txt
else
    # Fallback to installing common dependencies
    $UV pip install numpy pandas scikit-learn scipy
fi

# Write installed versions to file
echo "TabArena UV venv: ${TABARENA_UV_DIR}" >> "${HERE}/.setup/installed"
python -c "import torch; print('Torch version:', torch.__version__)" >> "${HERE}/.setup/installed"
python -c "from tabrepo import __version__; print('tabrepo version:', __version__)" >> "${HERE}/.setup/installed"

# Save activation command for exec.py
echo "source '${TABARENA_UV_DIR}/bin/activate'" > "${HERE}/uv_activate.sh"
chmod +x "${HERE}/uv_activate.sh"
