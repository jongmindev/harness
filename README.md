uv init
uv add git+https://github.com/EleutherAI/lm-evaluation-harness@main
uv add "lm_eval[hf,vllm]"   # 이거는 위랑 중복됨 ㅜㅠ
uv add langdetect immutabledict

# thuner-llm 때 했던 tasks yaml 파일을 그대로 사용하기 위해 설치 
- 장기적으로는 yaml 파일 및 harness 자체를 직접 수정해서 사용하는 것이 좋을 듯.
    - 그러려면 harness 설치 자체도 clone 후 -e 로 설치해야 할 듯.
uv pip install /home/s1/jongmin/snu-llm
uv pip install deepspeed
uv pip install transformer_engine
- 꽤나 설치해도 transformer_engine 때문에 안됨. 이거 설치하려면 한 세월일 듯.
    - task yaml 에 딸려있는 python script 를 수정하여 해결함.
    - 위에 설치했었던 패키지 제거
uv pip uninstall snullm deepspeed transformer-engine

(cf) uv run lm-eval run --help

