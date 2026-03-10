import os
import json
from glob import glob
import argparse


HOME = os.environ.get("HOME")
PROJECT_ROOT = f"{HOME}/core/evaluation/harness"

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
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--ckpt_root_dir", type=str, default=f"{HOME}/1_chatbot_v2/outputs")
    parser.add_argument("--mode", choices=["print_all", "print_imperfect", "listup"], default="print_all")
    args = parser.parse_args()

    if args.ckpt_path:
        assert os.path.exists(args.ckpt_path), f"Checkpoint path not found: {args.ckpt_path}"
    
    assert os.path.exists(args.ckpt_root_dir), f"Checkpoint root directory not found: {args.ckpt_root_dir}"
    
    return args

def get_all_ckpt_paths(args) -> list[str]:
    if args.ckpt_path:
        all_ckpt_paths = [args.ckpt_path]
    else:
        all_ckpt_paths = glob(f"{args.ckpt_root_dir}/**/checkpoint-*", recursive=True)
    return sorted(all_ckpt_paths)

def get_result_json_paths(ckpt_path: str):
    result_json_paths = glob(f"{PROJECT_ROOT}/results/{ckpt_path.replace('/', '__')}/results_*.json")
    return result_json_paths

def parse_score_from_result_jsons(result_json_paths: list[str], targets: list[tuple[str]]) -> dict[str, float]:

    json_datas = []
    # open each json file and append the results to the list
    for json_path in result_json_paths:
        with open(json_path, 'r') as f:
            json_datas.append(json.load(f)["results"])

    # Merge the dicts. But raise an error if there are duplicate keys.
    # - check duplicate keys
    all_keys = [k for data in json_datas for k in data.keys()]
    if len(all_keys) != len(set(all_keys)):
        raise KeyError(
            "\n\tOne or more dictionaries share the same keys."
            +
            "\n\t: This may be caused by duplicated evaluations."
        )
    # - merge the dicts
    data = {k: v for data in json_datas for k, v in data.items()}

    results = dict()
    for target in targets:
        task_name = target[0]
        task_name_simple = task_name.split("snullm-")[-1].split("snu-")[-1]

        metric = target[1]
        try:
            score = float(data[task_name][metric]) * 100
        except KeyError:
            score = -1

        results[task_name_simple] = score
    
    return results

def print_scores(results, delimiter: str, mode: str = "print_all"):
    task_names = list(results.keys())
    scores = [results[task_name] for task_name in task_names]

    if -1 not in scores:
        print(delimiter.join([f"{score:>.5f}" for score in scores]))
        print(delimiter.join(f"{task_name:>18}" for task_name in task_names))

def print_all(args, delimiter: str = "\t"):
    all_ckpt_paths = get_all_ckpt_paths(args)

    all_result_json_paths = {
        ckpt_path: get_result_json_paths(ckpt_path)
        for ckpt_path in all_ckpt_paths
    }

    all_parsed_scores = {
        ckpt_path: parse_score_from_result_jsons(result_json_paths, TARGETS)
        for ckpt_path, result_json_paths in all_result_json_paths.items()
    }

    for ckpt_path, parsed_scores in all_parsed_scores.items():
        alias = ckpt_path.split(args.ckpt_root_dir)[-1]

        print(f"@@@@@PATH: {ckpt_path}")
        print(alias, end=delimiter)
        print_scores(parsed_scores, delimiter)
        print("=" * 80)
        print()

def print_imperfect(args, delimiter: str = "\t"):
    all_ckpt_paths = get_all_ckpt_paths(args)



def main():
    args = parse_args()
    # all_ckpt_paths = get_all_ckpt_paths(args)

    # all_result_json_paths = {
    #     ckpt_path: get_result_json_paths(ckpt_path)
    #     for ckpt_path in all_ckpt_paths
    # }

    # # print cwd
    # print(f"CWD: {os.getcwd()}")

    # for ckpt_path, result_json_paths in all_result_json_paths.items():
    #     print(f"{ckpt_path}: ")
    #     print(f"\t\t{result_json_paths}")
    #     print()

    if args.mode == "listup":
        all_ckpt_paths = get_all_ckpt_paths(args)
        for ckpt_path in all_ckpt_paths:
            print(ckpt_path.split(args.ckpt_root_dir)[-1])
        print("Total:", len(all_ckpt_paths))
    else:
        print_all(args)


if __name__ == "__main__":
    main()
