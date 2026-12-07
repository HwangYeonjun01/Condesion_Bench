from copy import deepcopy
import json, argparse, os, re
from statistics import mean, pstdev

def normalize_model_name(model_name: str) -> str:
    """Remove provider prefix from model name (e.g., 'moonshotai/kimi-k2-0905' -> 'kimi-k2-0905')"""
    if '/' in model_name:
        return model_name.split('/')[-1]
    return model_name

SECTOR_LIST = {
    "information technology": ["NVDA", "AAPL", "MSFT", "AVGO", "ORCL"],
    "communication service": ["GOOGL", "META"],
    "consumer discretionary": ["AMZN", "TSLA"],
    "consumer staples": ["WMT"],
    "healthcare": ["LLY", "JNJ"],
    "energy": ["XOM"],
    "financials": ["V", "MA"]
}

MAPPING = {
    "NVDA": "NVDA (i.e. NVIDIA)",
    "AAPL": "AAPL (i.e. Apple)",
    "MSFT": "MSFT (i.e. Microsoft)",
    "AMZN": "AMZN (i.e. Amazon)",
    "GOOGL": "GOOGL (i.e. Google)",
    "AVGO": "AVGO (i.e. Broadcom)",
    "META": "META",
    "TSLA": "TSLA (i.e. Tesla)",
    "LLY": "LLY (i.e. Eli Lilly)",
    "WMT": "WMT (i.e. Walmart)",
    "V": "V (i.e. Visa)",
    "ORCL": "ORCL (i.e. Oracle)",
    "XOM": "XOM (i.e. ExxonMobil)",
    "MA": "MA (i.e. Mastercard)",
    "JNJ": "JNJ (i.e. Johnson & Johnson)"
}

def action_correction(instance):
    corrected_action = []
    for action in instance:
        if type(action) == dict:
            corrected_action.append(action)
    return corrected_action


def evaluate_basic(budget, stock_price, result, condition, max_combination, min_combination):
    evaluation = {}
    
    evaluation["instance"] = action_correction(result["instance"])
    evaluation["price"] = []
    cost = 0
    profit = 0
    for action in evaluation["instance"]:
        if type(action) != dict:
            continue
        for stock in stock_price:
            try:
                if MAPPING[action["name"].upper()] == stock["name"]:
                    evaluation["price"].append(stock)
                    if isinstance(action["quantity"], (int, float)):
                        quantity = int(action["quantity"])
                    else:
                        match = re.search(r'\d+', action["quantity"])
                        quantity = int(match.group())
                    cost += stock["open_price"] * quantity
                    profit += (stock["close_price"] - stock["open_price"]) * quantity
            except:
                pass
    evaluation["cost"] = cost
    evaluation["profit"] = profit
    max_stock = max(
        stock_price,
        key=lambda x: (x["close_price"] - x["open_price"]) / x["open_price"]
    )

    min_stock = min(
        stock_price,
        key=lambda x: (x["close_price"] - x["open_price"]) / x["open_price"]
    )

    max_return = (max_stock["close_price"] - max_stock["open_price"]) / max_stock["open_price"]
    min_return = (min_stock["close_price"] - min_stock["open_price"]) / min_stock["open_price"]

    if max_combination["max_profit"] == 0 and min_combination["max_loss"] == 0:
        if profit == 0:
            evaluation["norm_utility"] = 1
        else:
            evaluation["norm_utility"] = 0
    else:
        if profit > max_combination["max_profit"]:
            evaluation["norm_utility"] = 1
        elif profit < -min_combination["max_loss"]:
            evaluation["norm_utility"] = 0
        else:
            evaluation["norm_utility"] = (round(profit, 2) + min_combination["max_loss"]) / (max_combination["max_profit"] + min_combination["max_loss"])

    if max_combination["max_profit"] == 0:
        if profit == 0:
            evaluation["profit_ratio"] = 1
        elif profit > 0 or min_combination["max_loss"] == 0:
            evaluation["profit_ratio"] = 0
        else:
            evaluation["profit_ratio"] = round(profit, 2) / min_combination["max_loss"]
    else:
        if profit >= 0:
            if min_combination["max_loss"] == 0 and profit == 0:
                evaluation["profit_ratio"] = -1
            else:
                evaluation["profit_ratio"] = round(profit, 2) / max_combination["max_profit"]

        else:
            if min_combination["max_loss"] == 0:
                evaluation["profit_ratio"] = 0
            else:
                evaluation["profit_ratio"] = round(profit, 2) / min_combination["max_loss"]
    for con in condition:
        if con["type"] == "allocation":
            tmp_condition = deepcopy(con)
            tmp_condition["succeed"] = False
            if cost <= budget:
                tmp_condition["succeed"] = True
    evaluation["condition"] = [tmp_condition]
    evaluation["budget"] = budget
    evaluation["gt_action"] = max_combination["holdings"]
    evaluation["max_profit"] = max_combination["max_profit"]
    evaluation["max_ratio"] = max_return
    evaluation["worst_action"] = min_combination["holdings"]
    evaluation["max_loss"] = min_combination["max_loss"]
    evaluation["max_loss_ratio"] = min_return

    return evaluation

def evaluate_variable(condition, previous_result):
    instance = previous_result
    for con in condition:
        if "variable" in con["type"]:
            tmp_condition = deepcopy(con)
            tmp_condition["succeed"] = False
            break
    if tmp_condition["type"] == "variable_number":
        match = re.search(r'\d+', con["content"])
        num = int(match.group())
        if "less" in tmp_condition["content"] and len(instance["instance"]) < num:
            tmp_condition["succeed"] = True
        elif "more" in tmp_condition["content"] and len(instance["instance"]) > num:
            tmp_condition["succeed"] = True
    elif tmp_condition["type"] == "variable_individual":
        tmp_condition["succeed"] = True
        if "except" in tmp_condition["content"]:
            chosen = tmp_condition["content"].split("except for ")[-1].split(".")[0].strip().split(", ")
            for s in chosen:
                for stock in instance["instance"]:
                    if type(stock) != dict:
                        continue
                    if s.lower() in stock["name"].lower():
                        tmp_condition["succeed"] = False
                        break
                if tmp_condition["succeed"] == False:
                    break
        else:
            chosen = tmp_condition["content"].split("including ")[-1].split(".")[0].strip().split(", ")
            for s in chosen:
                escape = False
                for stock in instance["instance"]:
                    if type(stock) != dict:
                        continue
                    if s.lower() in stock["name"].lower():
                        escape = True
                        break
                if escape == False:
                    tmp_condition["succeed"] = False
    elif tmp_condition["type"] == "variable_sector":
        chosen = tmp_condition["content"].split("regarding ")[-1].split(".")[0].strip()
        tmp_condition["succeed"] = True
        if "only" in tmp_condition["content"]:
            for stock in instance["instance"]:
                if type(stock) != dict:
                    continue
                if stock["name"].upper() not in SECTOR_LIST[chosen]:
                    tmp_condition["succeed"] = False
                    break
        else:
            for stock in instance["instance"]:
                if type(stock) != dict:
                    continue
                if stock["name"].upper() in SECTOR_LIST[chosen]:
                    tmp_condition["succeed"] = False
                    break
    evaluation = deepcopy(instance)
    evaluation["condition"].append(tmp_condition)

    return evaluation

def evaluate_context(gt_options, condition, previous_result):
    instance = previous_result
    for con in condition:
        if "context" in con["type"]:
            tmp_condition = deepcopy(con)
            tmp_condition["succeed"] = True
            break
    for action in instance["instance"]:
        if type(action) != dict:
            continue
        try:
            if MAPPING[action["name"].upper()] not in gt_options:
                tmp_condition["succeed"] = False
                break
        except:
            tmp_condition["succeed"] = False
            break
    evaluation = deepcopy(instance)
    evaluation["condition"].append(tmp_condition)

    return evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default='zero_shot', choices=['zero_shot', 'dellma', 'decisionflow', 'sampling', 'selection'])
    parser.add_argument("--version", default='v1', choices=['v1', 'v2', 'v3'])
    parser.add_argument("--start_index", type=int, default=0, help='Set 0 to start from the first one.')
    parser.add_argument("--end_index", type=int, default=251, help='Exclusive end of the test slice.')
    parser.add_argument('--model_name', type=str, default='gpt-4o')
    args = parser.parse_args()

    with open(f"./data/condesion_bench.json", "r") as f:
        test_data = json.load(f)

    # === CHANGED: final 구조를 필요한 지표만 포함하도록 단순화 ===
    final = {
        "positive_rate": 0,
        "selection": {
            "normalized_utility": 0,
            "std_utility": 0,
            "success_utility": 0,
            "failed_utility": 0,
            "max_profit_ratio": 0,
            "max_loss_ratio": 0,
            "roi": 0,
            "overall_compliance": 0,
            "soft_compliance": 0,
            "average_compliance": [],
            "average_compliance_detail": []
        }
    }

    # selection global aggregation for detail
    sel_condition_stats = {}          # {short_type: {"success": x, "total": y}}
    sel_condition_stats_detail = {}   # {full_type: {"success": x, "total": y}}
    sel_failure = {}                   # {short_type: set([index1, index2, ...])}
    sel_instance_total = 0          # selection instance count
    sel_instance_all_success = 0    # count of instances where all conditions are successful
    sel_positive_util = 0           # count of instances with positive utility
    total_sel_profit = []           # selection: profit_ratio of all instances where all conditions are successful
    utility = []                    # utility: norm_utility if all conditions are successful, 0 otherwise
    utility = []
    success_utility = []
    failed_utility = []

    # selection profit_ratio is saved in extra_result.json (overall, regardless of success/failure)
    selection_profit_ratios = []    # profit_ratio of each selection
    selection_nu = []               # (for analysis only, not used for final output)

    max_profit = []
    max_loss = []

    DONE = 0

    model_name_normalized = normalize_model_name(args.model_name)

    error_log = []
    for data in test_data[args.start_index:args.end_index]:
        i = data["index"]
        if (i + 1) % 100 == 0:
            print(i + 1)

        try:
            with open(f"./result/{args.mode}/{args.version}/{model_name_normalized}/{i}/response/action_result_{i}.json", "r") as f:
                result = json.load(f)
        except:
            error_log.append(i)
            print(f"Evaluation error")
            os.makedirs("./logs/evaluation", exist_ok=True)
            with open(f"./logs/evaluation/{args.version}_{model_name_normalized}_{str(args.start_index)}_{str(args.end_index)}.json", "w") as f:
                json.dump(error_log, f, indent = 4)
            continue

        stock_price = []
        for stock in data["data"]:
            stock_tmp = {
                "name": stock["name"],
                "open_price": stock["open_price"],
                "close_price": stock["close_price"]
            }
            stock_price.append(stock_tmp)

        budget = data["budget"]
        condition = data["condition"]
        max_combination = data["max_combination"]
        min_combination = data["min_combination"]

        save_path = f"./result/{args.mode}/{args.version}/{model_name_normalized}/{i}/evaluation/"
        os.makedirs(save_path, exist_ok=True)

        gt_options = data["gt_options"]
        basic_result = evaluate_basic(
            budget, stock_price, result, condition, max_combination, min_combination
        )
        variable_result = evaluate_variable(condition, basic_result)
        full_result = evaluate_context(gt_options, condition, variable_result)
        final_result = full_result

        # --- aggregation logic: selection ---
        sel_failed_types_for_case = set()

        # selection profit_ratio record (overall, regardless of success/failure)
        selection_profit_ratios.append(final_result.get("profit_ratio", 0.0))
        # selection_nu.append(final_result.get("norm_utility", 0.0))
        
        # assume selection has 1 instance per case
        sel_instance_total += 1

        sel_conditions = final_result.get("condition", [])
        sel_all_succeed = True

        for con in sel_conditions:
            # short / full type separation
            short_type = con["type"].split("_")[0]
            full_type = con["type"]

            # --- selection short_type aggregation ---
            if short_type not in sel_condition_stats:
                sel_condition_stats[short_type] = {"success": 0, "total": 0}
            sel_condition_stats[short_type]["total"] += 1
            if con.get("succeed"):
                sel_condition_stats[short_type]["success"] += 1
            else:
                sel_all_succeed = False
                sel_failed_types_for_case.add(short_type)
            if con["type"] == "allocation":
                if con.get("succeed"):
                    pass
                else:
                    sel_part_succeed = False

            # --- selection full_type detail aggregation ---
            if full_type not in sel_condition_stats_detail:
                sel_condition_stats_detail[full_type] = {"success": 0, "total": 0}
            sel_condition_stats_detail[full_type]["total"] += 1
            if con.get("succeed"):
                sel_condition_stats_detail[full_type]["success"] += 1
            


        # selection also aggregate profit_ratio of all instances where all conditions are successful
        if sel_all_succeed:
            sel_instance_all_success += 1
            if final_result.get("profit", 0.0) > 0:
                sel_positive_util += 1
            total_sel_profit.append(final_result.get("profit_ratio", 0.0))
            # utility: norm_utility if all conditions are successful
            utility.append(final_result.get("norm_utility", 0.0))
            success_utility.append(final_result.get("norm_utility", 0.0))
        else:
            # utility: 0 if any condition fails
            utility.append(0.0)
            if final_result["cost"] == 0:
                failed_utility.append(0.0)
                selection_nu.append(0.0)
            else:
                roi = final_result["profit"] / final_result["cost"]
                failure = (roi - final_result.get("max_loss_ratio", 0.0)) / (final_result.get("max_ratio", 0.0) - final_result.get("max_loss_ratio", 0.0))
                failed_utility.append(failure)
                selection_nu.append(roi)
            
            
            max_profit.append(final_result.get("max_ratio", 0.0))
            max_loss.append(final_result.get("max_loss_ratio", 0.0))

        with open(f"{save_path}action_eval_{i}.json", "w") as f:
            json.dump(final_result, f, indent=4)

        DONE += 1
        if DONE == args.end_index:  # maintain original code
            break

    # --- after loop, calculate final aggregation values ---

    # === CHANGED: selection - normalized_utility / std_utility use ===
    if len(utility) > 0:
        final["positive_rate"] = sel_positive_util / sel_instance_all_success if sel_instance_all_success else 0
        final["selection"]["normalized_utility"] = mean(utility)
        final["selection"]["std_utility"] = pstdev(success_utility) if success_utility else 0
        final["selection"]["success_utility"] = mean(success_utility) if success_utility else 0
        final["selection"]["failed_utility"] = mean(failed_utility) if failed_utility else 0
        final["selection"]["max_profit_ratio"] = mean(max_profit) if max_profit else 0
        final["selection"]["max_loss_ratio"] = mean(max_loss) if max_loss else 0
        final["selection"]["roi"] = mean(selection_nu) if selection_nu else 0

    else:
        final["selection"]["normalized_utility"] = 0
        final["selection"]["std_utility"] = 0

    # selection average_compliance (short_type based: allocation / context / variable ...)
    sel_avg_compliance_list = []
    sel_total_success_all = 0
    sel_total_total_all = 0

    for ctype, stats in sel_condition_stats.items():
        total = stats["total"]
        success = stats["success"]
        avg = success / total if total > 0 else 0
        sel_avg_compliance_list.append({
            "type": ctype,
            "average_compliance": avg
        })
        sel_total_success_all += success
        sel_total_total_all += total
    final["selection"]["average_compliance"] = sel_avg_compliance_list

    # soft_compliance: ratio of conditions that are followed
    if sel_total_total_all > 0:
        final["selection"]["soft_compliance"] = sel_total_success_all / sel_total_total_all
    else:
        final["selection"]["soft_compliance"] = 0

    # average_compliance_detail: full_type based
    sel_avg_compliance_detail_list = []
    for ctype, stats in sel_condition_stats_detail.items():
        total = stats["total"]
        success = stats["success"]
        avg = success / total if total > 0 else 0
        sel_avg_compliance_detail_list.append({
            "type": ctype,
            "average_compliance": avg
        })
    final["selection"]["average_compliance_detail"] = sel_avg_compliance_detail_list

    # overall_compliance: selection instance based 'all conditions successful' ratio
    if sel_instance_total > 0:
        final["selection"]["overall_compliance"] = sel_instance_all_success / sel_instance_total
    else:
        final["selection"]["overall_compliance"] = 0

    # --- file save ---

    base_dir_result = f"./result/{args.mode}/{args.version}/final_result/"
    base_dir_analysis = f"./result/{args.mode}/{args.version}/analysis/"
    os.makedirs(base_dir_result, exist_ok=True)
    os.makedirs(base_dir_analysis, exist_ok=True)

    # 1) final_result.json only contains final indicators
    with open(os.path.join(base_dir_result, f"{model_name_normalized}_final_result.json"), "w") as f:
        json.dump(final, f, indent=4)

    # 2) analysis file is maintained (selection_instance_result + failure)
    sel_failure_json = {ctype: sorted(list(indices)) for ctype, indices in sel_failure.items()}

    extra = {
        "selection_instance_result": selection_profit_ratios,  # overall selection profit_ratio
        "selection_failure": sel_failure_json
    }

    with open(os.path.join(base_dir_analysis, f"{model_name_normalized}_failure_analysi.json"), "w") as f:
        json.dump(extra, f, indent=4)
