#!/bin/bash
# Create the tested environment of one domain in .venvs/<domain>. No admin rights needed.
#   ./setup.sh toy_problem | mujoco_based_sim | maniskill
#   source .venvs/<domain>/activate
# Needs uv (toy_problem) or micromamba, mamba or conda (the two simulators, which compile some packages).
set -euo pipefail
cd "$(dirname "$0")"
domain=${1:?which domain?}; env=$PWD/.venvs/$domain; req=$PWD/domains/$domain/env; export PYTHONNOUSERSITE=1
[ -d "$req" ] || { echo "unknown domain: $domain"; exit 1; }
[ -e "$env" ] && { echo "$env exists; move it away first"; exit 1; }

case $domain in
toy_problem)
  uv venv -q --managed-python --python 3.8 "$env"
  uv pip install --python "$env/bin/python" --index-strategy unsafe-best-match -r "$req/requirements.txt"
  uv pip install --python "$env/bin/python" --no-deps -e .
  echo "source $env/bin/activate" > "$env/activate" ;;
mujoco_based_sim | maniskill)
  conda=$(command -v micromamba || command -v mamba || command -v conda) || { echo "install micromamba, mamba or conda first"; exit 1; }
  "$conda" create -y -q -p "$env" --file "$req/conda-linux-64.lock"
  cat > "$env/activate" <<EOF
export CONDA_PREFIX=$env PATH=$env/bin:\$PATH PYTHONNOUSERSITE=1
EOF
  if [ "$domain" = mujoco_based_sim ]; then
    mujoco=${MUJOCO_PY_MUJOCO_PATH:-$HOME/.mujoco/mujoco210}
    if [ ! -d "$mujoco" ]; then
      mkdir -p "$(dirname "$mujoco")"; tgz=$(mktemp)
      curl -fsSL https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz -o "$tgz"
      echo "a436ca2f4144c38b837205635bbd60ffe1162d5b44c87df22232795978d7d012  $tgz" | sha256sum -c -
      tar xzf "$tgz" -C "$(dirname "$mujoco")"
    fi
    cat >> "$env/activate" <<EOF
export MUJOCO_PY_MUJOCO_PATH=$mujoco LD_LIBRARY_PATH=$mujoco/bin:/usr/lib/nvidia:$env/lib:\${LD_LIBRARY_PATH:-}
export CPATH=$env/include LIBRARY_PATH=$env/lib
EOF
  fi
  bin=$env/bin/x86_64-conda-linux-gnu
  export CC=$bin-gcc CXX=$bin-g++ FC=$bin-gfortran F77=$bin-gfortran F90=$bin-gfortran
  export AR=$bin-ar RANLIB=$bin-ranlib NM=$bin-nm STRIP=$bin-strip
  set +u; source "$env/activate"; set -u
  echo "export CC=$CC CXX=$CXX" >> "$env/activate"
  python -m pip install --no-input --no-deps -r "$req/requirements.txt"
  python -m pip install --no-input --no-deps -e .
  [ "$domain" = maniskill ] || python -c "import mujoco_py" ;;  # compiles mujoco-py
esac
echo "done: source .venvs/$domain/activate"
