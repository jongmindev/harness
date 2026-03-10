# uv 환경 설정

```bash
uv init
uv add git+https://github.com/EleutherAI/lm-evaluation-harness@main
uv add "lm_eval[hf,vllm]"           # 이거는 위랑 중복됨 ㅜㅠ
uv add langdetect immutabledict     # for ifeval, ko-ifeval

uv run lm-eval run --help           # 도움말
```

# SnuLLM tasks 통합 과정

## Try 1: snullm 설치 (기각)
``` bash
# Invalid. Do not run this.
uv pip install /home/s1/jongmin/snu-llm
uv pip install deepspeed
uv pip install transformer_engine
```
- 장기적으로는 yaml 파일 및 harness 자체를 직접 수정해서 사용하는 것이 좋을 듯.
- 꽤나 설치해도 `transformer_engine` 때문에 안됨. 이거 설치하려면 한 세월일 듯.

## Try 2: snullm task 폴더 (yaml 및 utils python script) 만 가져오기 (최종)

- utils python script 에서 snullm 관련 import 수정.
    - lm-eval 로 단순 수정    
- 위에 설치했었던 패키지 제거
    ```bash
    uv pip uninstall snullm deepspeed transformer-engine
    ```
- 가져온 snullm task 폴더를 lm-eval 명령어 실행할 때 인자로 전달
    ```bash
    uv run lm-eval run \
        --include_path {path/to/tasks} \
        ...
    ```

# Usage

- single run
    ```bash
    cd scripts

    # local saved model
    sbatch run_{partition}.sh {model_ckpt_path}

    # hf repo model
    sbatch run_{partition}.sh {model_id} --ignore
    ```
- multiple runs
    ```bash
    cd scripts

    # Usage:
    bash submit_all_ckpts.sh <partition> <root_dir>

    # Example:
    bash submit_all_ckpts.sh P2 /shared/s1/models
    ```
