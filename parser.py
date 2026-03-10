import os
from glob import glob
import json
import argparse


TARGETS = [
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

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--mode", choices=["print_all", "check_single"], default="print_all")
    args = parser.parse_args()
    return args

def get_result_json_basename(model: str):
    return args.model.replace('/', '__')

def get_result_json_paths(args):
    if args.model:
        result_path = f"results/{get_result_json_basename(args.model)}/"
        assert os.path.exists(result_path), f"Result path not found: {result_path}"
        result_json_paths = [result_path]
    else:
        # get list of folders in the results directory
        result_json_paths = glob('results/*/')
    return result_json_paths

def parse_from_jsons(json_paths: list[str], targets: list[tuple[str]]) -> dict[str, float]:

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

DELIMITER = os.environ.get("DELIMITER", "\t")

def print_results(results):
    task_names = list(results.keys())
    scores = [results[task_name] for task_name in task_names]

    print(DELIMITER.join([f"{score:>.5f}" for score in scores]))
    print(DELIMITER.join(f"{task_name:>18}" for task_name in task_names))

def print_all_models(result_json_paths):
    for json_path in sorted(result_json_paths):
        print(f"Parsing: {json_path}")

        # get paths of results json files
        results_json_paths = glob(f'{json_path}/results_*.json')
        # parse
        try:
            results = parse_from_jsons(results_json_paths, TARGETS)
        except KeyError as e:
            print(f"Error: {e}")
            continue

        alias = json_path
        prefix = "results/__home__s1__jongmin__1_chatbot_v2__outputs__sft__trl__thunder-chat-1B__dataset_v0__"
        if json_path.startswith(prefix):
            alias = alias.removeprefix(prefix)
            # alias = alias.split("__seed42__")[0]
        print(alias, end=DELIMITER)

        print_results(results)
        print("=" * 80)
        print()

# def check_non_evaluated_models(models):
#     for model in sorted(models):
#         # get paths of results json files
#         results_json_paths = glob(f'results/{get_result_json_basename(model)}/results_*.json')
#         # parse
#         try:
#             results = parse_from_jsons(results_json_paths, TARGETS)
#         except KeyError as e:
#             print(f"Error: {e}")
#             continue

if __name__ == "__main__":
    args = parse_args()
    models = get_result_json_paths(args)

    if args.mode == "print_all":
        print_all_models(models)
    # elif args.mode == "check_single":
    #     print_all_models(models)
    # else:
    #     raise ValueError(f"Invalid mode: {args.mode}")

    
