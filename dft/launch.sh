#!/bin/bash
# One UrsaDFT-PW ground state or relaxation. The container sees the source
# tree at its host path because the PAW datasets are compiled in as that path.
set -euo pipefail
REPO=/home/Ubuntu/Ursa-XAS/UrsaDFT-PW
CASE=$(realpath "$1")
exec docker run --rm --gpus '"device=0"' --ipc=host \
  -v "$REPO:$REPO" -v "$CASE:/work" -w /work \
  --entrypoint bash ursadft-pw:dev -c "
set -euo pipefail
export LD_LIBRARY_PATH=$REPO/build:\${LD_LIBRARY_PATH:-}
export URSADFT_PAWDATASET_ROOT=$REPO/PAWdataset
# Containers share the host's shared memory, and each one numbers its
# processes from 1, so the solver's default segment name collides.
# A per-launch id keeps those names apart.
export SLURM_JOB_ID=gf${RANDOM}$$
export OMP_NUM_THREADS=\${OMP_NUM_THREADS:-8}
export OMPI_MCA_pml=ucx
export UCX_TLS=sm,self,cuda_copy,cuda_ipc
export UCX_MEMTYPE_CACHE=n
mpirun --bind-to none --allow-run-as-root -n 1 $REPO/build/src/ursadft-pw input.json
chmod -R a+rwX . 2>/dev/null || true
"
