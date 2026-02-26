import os
from glob import glob
import json


# get list of folders in the results directory
models = glob('../results/*/')

def parse_from_jsons(json_paths: list[str]) -> dict[str, float]:
    targets = [
        ("snullm-hellaswag", "acc_norm,none"),
        ("snullm-winogrande", "acc,none"),
        ("snullm-openbookqa", "acc,none"),
        ("snullm-arc_easy", "acc,none"),
        ("snullm-arc_challenge", "acc,none"),
        ("snullm-mmlu", "acc,none"),
        ("snullm-gsm8k", "exact_match,flexible-extract"),
        ("snullm-ifeval", "inst_level_loose_acc,none"),
        ("snullm-kobest_hellaswag", "acc_norm,none"),
        ("snullm-snu-ko-winogrande", "acc,none"),
        ("snullm-snu-ko-lambada", "acc,none"),
        ("snullm-snu-ko-arc-easy", "acc,none"),
        ("snullm-snu-ko-arc-challenge", "acc,none"),
        ("snullm-kmmlu", "acc,none"),
        ("snullm-snu-ko-gsm8k", "exact_match,flexible-extract"),
        ("snullm-snu-ko-ifeval", "inst_level_loose_acc,none")
    ]

    json_datas = []
    # open each json file and append the results to the list
    for json_path in json_paths:
        with open(json_path, 'r') as f:
            json_datas.append(json.load(f)["results"])

    # Merge the dicts. But raise an error if there are duplicate keys.
    # - check duplicate keys
    all_keys = [k for data in json_datas for k in data.keys()]
    if len(all_keys) != len(set(all_keys)):
        raise KeyError("One or more dictionaries share the same keys.")
    # - merge the dicts
    data = {k: v for data in json_datas for k, v in data.items()}

    results = dict()
    for target in targets:
        task_name = target[0]
        metric = target[1]
        task_name_simple = task_name.split("snullm-")[-1].split("snu-")[-1]
        results[task_name_simple] = float(data[task_name][metric]) * 100
    
    return results

def print_results(results):
    task_names = list(results.keys())
    scores = [results[task_name] for task_name in task_names]

    print("\t".join([f"{score:>.5f}" for score in scores]))
    print("\t".join(f"{task_name:>18}" for task_name in task_names))

for model in models:
    print(f"Parsing: {model}")

    # get paths of results json files
    results_json_paths = glob(f'{model}/results_*.json')
    # parse
    try:
        results = parse_from_jsons(results_json_paths)
    except KeyError as e:
        print(f"Error: {e}")
        continue

    alias = model
    prefix = "__home__s1__jongmin__1_chatbot_v2__outputs__sft__trl__thunder-chat-1B__dataset_v0__"
    if model.startswith(prefix):
        alias = alias.removeprefix(prefix)
        alias = alias.split("__seed42__")[0]
    print(alias, end="\t")

    print_results(results)
    print("=" * 80)
    print()

    
