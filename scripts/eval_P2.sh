#!/bin/bash
#SBATCH --job-name=eval_2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100GB
#SBATCH --time=12:00:00
#SBATCH --partition=P2
#SBATCH --output=logs/%x/%j.log

PROJ_DIR="$HOME/core/evaluation/harness"
cd $PROJ_DIR

export NPROC_PER_NODE=$SLURM_GPUS_ON_NODE
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=$((10000 + (SLURM_JOB_ID % 50000)))
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export DISTRIBUTED_BACKEND=nccl
export NCCL_P2P_DISABLE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export NCCL_DEBUG=WARN

export HF_HUB_OFFLINE=1         # HF HUB 연결하지 않고 cache 사용 (offline mode)

echo "=============================================================="
echo " SLURM JOB INFORMATION"
echo "--------------------------------------------------------------"
echo " Job ID        : $SLURM_JOB_ID"
echo " Job Name      : $SLURM_JOB_NAME"
echo " Nodes         : $SLURM_NNODES"
echo " Tasks/node    : $SLURM_NTASKS_PER_NODE"
echo " GPUs/node     : $SLURM_GPUS_ON_NODE"
echo " CPUs/Task     : $SLURM_CPUS_PER_TASK"
echo " Partition     : $SLURM_JOB_PARTITION"
echo " Mem Alloc     : $SLURM_MEM_PER_NODE"
echo " Dist. Backend : $DISTRIBUTED_BACKEND"
echo " NCCL_P2P_DISABLE : True"
echo "=============================================================="
echo " Runtime ENV"
echo "--------------------------------------------------------------"
echo " OMP_NUM_THREADS = $OMP_NUM_THREADS"
echo " MASTER_ADDR     = $MASTER_ADDR"
echo " MASTER_PORT     = $MASTER_PORT"
echo " NPROC_PER_NODE  = $NPROC_PER_NODE"
echo " SLURM_NODELIST  = $SLURM_JOB_NODELIST"
echo "=============================================================="
echo ""

MODEL_TO_EVAL=$1
TP=1
# DP=$SLURM_GPUS_ON_NODE
DP=1
OUTPUT_PATH="$PROJ_DIR/results"
MODEL_ARGS_VLLM="\
pretrained=$MODEL_TO_EVAL,\
tensor_parallel_size=$TP,\
data_parallel_size=$DP,\
gpu_memory_utilization=0.6,\
max_model_len=4096,\
trust_remote_code=True,\
dtype=bfloat16,\
enforce_eager=False"        # CUDA graph 없이 일반 PyTorch eager execution으로 실행할지 여부
# GEN_KWARGS='{"chat_template_kwargs": {"enable_thinking": false}}'


# check if MODEL_TO_EVAL is a valid path
if [ ! -d "$MODEL_TO_EVAL" ] && [ "$2" != "--ignore" ]; then
    echo "Error: Invalid model path: $MODEL_TO_EVAL"
    exit 1
fi

run_job_math () {
    local tasks="$1"
    local system_instruction="$2"
    local batch_size="auto"
    echo "=============================================================="
    echo "TASKS               : $tasks"
    echo "SYSTEM_INSTRUCTION  : $system_instruction"
    echo "MODEL_ARGS_VLLM     : $MODEL_ARGS_VLLM"
    echo "GEN_KWARGS          : $GEN_KWARGS"
    echo "TP                  : $TP"
    echo "DP                  : $DP"
    echo "OUTPUT_PATH         : $OUTPUT_PATH"
    echo "BATCH_SIZE          : $batch_size"
    echo "apply_chat_template : True"
    echo "=============================================================="
    echo ""

    uv run lm_eval run \
        --include_path "$PROJ_DIR/src/custom_tasks/snullm-benchmark-compact" \
        --tasks $tasks \
        --system_instruction "$system_instruction" \
        --model vllm \
        --model_args $MODEL_ARGS_VLLM \
        --batch_size $batch_size \
        --apply_chat_template \
        --output_path $OUTPUT_PATH \
        --log_samples
        # --gen_kwargs "$GEN_KWARGS" \
    
    echo ""
    echo "**************************************************************"
    echo ""
    echo ""
    echo ""
}

run_job_others() {
    local tasks="$1"
    local system_instruction="$2"
    local batch_size="auto"
    local model_args_vllm="\
pretrained=$MODEL_TO_EVAL,\
tensor_parallel_size=$TP,\
data_parallel_size=$DP,\
gpu_memory_utilization=0.6,\
max_model_len=4096,\
trust_remote_code=True,\
dtype=bfloat16,\
enforce_eager=False"
    echo "=============================================================="
    echo "TASKS               : $tasks"
    echo "SYSTEM_INSTRUCTION  : $system_instruction"
    echo "MODEL_ARGS_VLLM     : $model_args_vllm"
    echo "GEN_KWARGS          : $GEN_KWARGS"
    echo "TP                  : $TP"
    echo "DP                  : $DP"
    echo "OUTPUT_PATH         : $OUTPUT_PATH"
    echo "BATCH_SIZE          : $batch_size"
    echo "apply_chat_template : True"
    echo "=============================================================="
    echo ""

    uv run lm_eval run \
        --include_path "$PROJ_DIR/src/custom_tasks/snullm-benchmark-compact" \
        --tasks $tasks \
        --system_instruction "$system_instruction" \
        --model vllm \
        --model_args $model_args_vllm \
        --batch_size $batch_size \
        --apply_chat_template \
        --output_path $OUTPUT_PATH \
        --log_samples
        # --gen_kwargs "$GEN_KWARGS" \
    
    echo ""
    echo "**************************************************************"
    echo ""
    echo ""
    echo ""
}

tasks="snullm-benchmark-full-en-except-math"
system_instruction="You are Thunder-LLM, developed by the SNU Thunder Laboratory, a helpful and kind assistant that provides accurate information."
run_job_others "$tasks" "$system_instruction"

tasks="snullm-benchmark-full-ko-except-math"
system_instruction="당신은 SNU thunder(천둥) 연구실에서 개발한 Thunder-LLM으로서, 정확한 정보를 제공하는 유용하고 친절한 도우미입니다."
run_job_others "$tasks" "$system_instruction"

tasks="snullm-gsm8k"
system_instruction="You are an expert, precise, and patient mathematical assistant. Think carefully and reason through the following math problem to arrive at the answer. Write your answer as a number following 'The answer is'. Let's think step by step."
run_job_math "$tasks" "$system_instruction"

tasks="snullm-snu-ko-gsm8k"
system_instruction="당신은 수학을 잘하고 정확하며 인내심 있는 전문적인 도우미입니다. 다음 수학 문제를 주의 깊게 생각하고 추론하여 답을 도출하세요. 답은 #### 뒤에 숫자로 쓰세요. 단계별로 생각해 봅시다."
run_job_math "$tasks" "$system_instruction"
