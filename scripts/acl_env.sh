cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="$PWD/.deps/acl/bin:$PATH" PYTHONPATH="$PWD:$PWD/samsum" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p logs outputs/acl_joint_evaluation
