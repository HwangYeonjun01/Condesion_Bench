import argparse
import json
import os
from statistics import mean

if __package__:
    from .evaluation import evaluate_basic, evaluate_context, evaluate_variable, normalize_model_name
else:
    from evaluation import evaluate_basic, evaluate_context, evaluate_variable, normalize_model_name


def all_conditions_satisfied(evaluation):
    return all(condition["succeed"] for condition in evaluation["condition"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="sampling")
    parser.add_argument("--version", type=str, default="v1", choices=["v1", "v2", "v3"])
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=251)
    parser.add_argument("--model_name", type=str, default="gpt-4o")
    parser.add_argument("--sample_num", type=int, default=1)
    args = parser.parse_args()

    with open("./data/condesion_bench.json", "r") as f:
        test_data = json.load(f)

    model_name = normalize_model_name(args.model_name)

    best_utilities = []
    avg_action_utilities = []
    constraint_stats = {}
    max_compliances = []
    mean_compliances = []

    error_log = []
    for data in test_data[args.start_index:args.end_index]:
        i = data["index"]

        try:
            with open(
                f"./result/{args.mode}/{args.version}/{model_name}/{i}/response/sample{args.sample_num}/sample_result_{i}.json",
                "r"
            ) as f:
                result = json.load(f)
        except FileNotFoundError:
            error_log.append(i)
            print(f"Missing response for index {i}")
            os.makedirs("./logs/evaluation", exist_ok=True)
            with open(f"./logs/evaluation/sample_{args.version}_{model_name}_{str(args.start_index)}_{str(args.end_index)}.json", "w") as f:
                json.dump(error_log, f, indent = 4)
            continue

        stock_price = [
            {
                "name": s["name"],
                "open_price": s["open_price"],
                "close_price": s["close_price"]
            }
            for s in data["data"]
        ]

        save_path = f"./result/{args.mode}/{args.version}/{model_name}/{i}/evaluation/sample{args.sample_num}/"
        os.makedirs(save_path, exist_ok=True)

        evaluated_actions = []
        masked_utilities = []
        compliance = []

        for cand in result["result"]:
            basic = evaluate_basic(
                data["budget"], stock_price, cand, data["condition"],
                data["max_combination"], data["min_combination"]
            )
            variable_result = evaluate_variable(data["condition"], basic)
            final = evaluate_context(data["gt_options"], data["condition"], variable_result)
            evaluated_actions.append(final)

            satisfied = all_conditions_satisfied(final)
            masked_utilities.append(final["norm_utility"] if satisfied else 0.0)
            compliance.append(int(satisfied))

        # per-action evaluation save
        with open(os.path.join(save_path, f"sample_eval_{i}.json"), "w") as f:
            json.dump(evaluated_actions, f, indent=4)

        # best-based utility
        best_util = max(masked_utilities) if masked_utilities else 0.0
        best_utilities.append(best_util)

        # action-average utility (constraint-aware)
        nonzero_utilities = [utility for utility in masked_utilities if utility != 0]
        if nonzero_utilities:
            avg_action_utilities.append(mean(nonzero_utilities))

        max_compliances.append(max(compliance, default=0))
        mean_compliances.append(mean(compliance) if compliance else 0)

        # constraint compliance (best based)
        if best_util > 0:
            best_idx = masked_utilities.index(best_util)
            best_eval = evaluated_actions[best_idx]
            for con in best_eval["condition"]:
                ctype = con["type"]
                if ctype not in constraint_stats:
                    constraint_stats[ctype] = {"success": 0, "total": 0}
                constraint_stats[ctype]["total"] += 1
                if con["succeed"]:
                    constraint_stats[ctype]["success"] += 1

    final = {
        "overall_normalized_utility_best": (
            mean(best_utilities) if best_utilities else 0
        ),
        "overall_normalized_utility_action_avg": (
            mean(avg_action_utilities) if avg_action_utilities else 0
        ),
        "max_compliance":(
            mean(max_compliances) if max_compliances else 0
        ),
        "mean_compliance":(
            mean(mean_compliances) if mean_compliances else 0
        ),
        "constraint_compliance": [
            {
                "type": k,
                "compliance": v["success"] / v["total"]
            }
            for k, v in constraint_stats.items()
        ]
    }

    save_dir = f"./result/{args.mode}/{args.version}/final_result/sample{args.sample_num}/"
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, f"{model_name}_final_result.json"), "w") as f:
        json.dump(final, f, indent=4)
