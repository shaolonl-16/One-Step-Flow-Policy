#!/usr/bin/env bash
# Fetch the simulator sources used by ManiFlow; keep them outside the release package.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_dir="${OFP_SIM_SOURCE_DIR:-$repo_dir/external/ManiFlow}"
repository="${OFP_SIM_REPOSITORY:-https://github.com/geyan21/ManiFlow_Policy.git}"
revision="ef2f116f1f90163ed36e657b8c5503740bb468af"

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--download-only" ) ]]; then
    echo "Usage: bash scripts/setup_sim.sh [--download-only]" >&2
    exit 2
fi

if [[ ! -d "$source_dir/.git" ]]; then
    if [[ -e "$source_dir" ]]; then
        echo "Source directory already exists: $source_dir. Set OFP_SIM_SOURCE_DIR to a new directory." >&2
        exit 1
    fi
    git init -q "$source_dir"
    git -C "$source_dir" remote add origin "$repository"
    git -C "$source_dir" config remote.origin.promisor true
    git -C "$source_dir" config remote.origin.partialclonefilter blob:none
    git -C "$source_dir" sparse-checkout init --cone
    git -C "$source_dir" sparse-checkout set \
        third_party/gym-0.21.0 third_party/rrl-dependencies \
        third_party/mujoco-py-2.1.2.14 third_party/dexart-release third_party/pytorch3d
    git -C "$source_dir" fetch --filter=blob:none --depth 1 origin "$revision"
    git -C "$source_dir" checkout --detach FETCH_HEAD
fi
if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected simulator revision $revision. Set OFP_SIM_SOURCE_DIR to a new directory." >&2
    exit 1
fi
git -C "$source_dir" diff --exit-code --quiet HEAD -- third_party || {
    echo "Simulator sources have local changes; restore them or choose a new OFP_SIM_SOURCE_DIR." >&2
    exit 1
}
echo "Simulator sources: $source_dir ($revision)"
if [[ "${1:-}" == "--download-only" ]]; then
    exit 0
fi

# Set up MuJoCo, CUDA and rendering libraries first; see docs/OFP_INSTALL.md.
python -m pip install -r "$repo_dir/scripts/requirements-ofp-sim.txt"
for package in gym-0.21.0 rrl-dependencies/mjrl rrl-dependencies/mj_envs \
    mujoco-py-2.1.2.14 dexart-release pytorch3d; do
    python -m pip install --no-build-isolation -e "$source_dir/third_party/$package"
done
