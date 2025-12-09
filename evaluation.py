from copy import deepcopy
import json, argparse, os, re
from statistics import mean, pstdev

def normalize_model_name(model_name: str) -> str:
    """Remove provider prefix from model name (e.g., 'moonshotai/kimi-k2-0905' -> 'kimi-k2-0905')"""
    if '/' in model_name:
        return model_name.split('/')[-1]
    return model_name

SECTOR_LIST = {
    "technology": ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "AVGO", "META", "ORCL", "TSLA"],
    "healthcare": ["LLY", "JNJ"],
    "financials": ["V", "MA"],
    "energy": ["XOM"],
    "consumer staples": ["WMT"]
}
DONE = 0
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
STOCK_LIST = ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "AVGO", "META", "TSLA", "LLY", "WMT", "V", "ORCL", "XOM", "MA", "JNJ"]

def action_correction(instance):
    corrected_action = []
    for action in instance:
        if type(stock) == dict:
            corrected_action.append(action)
    return corrected_action
            

def evaluate_basic(budget, stock_price, result, constraint, max_combination, min_combination):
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
                    cost += stock["open_price"] * int(action["quantity"])
                    profit += (stock["close_price"] - stock["open_price"]) * int(action["quantity"])
            except:
                pass
    evaluation["cost"] = cost
    evaluation["profit"] = profit
    if max_combination["max_profit"] == 0 and min_combination["max_loss"] == 0:
        if profit == 0:
            evaluation["norm_utility"] = 1
        else:
            evaluation["norm_utility"] = 0
    else:
        evaluation["norm_utility"] = (profit + min_combination["max_loss"]) / (max_combination["max_profit"] + min_combination["max_loss"])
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
    for con in constraint:
        if con["type"] == "resource":
            tmp_constraint = deepcopy(con)
            tmp_constraint["succeed"] = False
            if cost <= budget:
                tmp_constraint["succeed"] = True
    evaluation["constraint"] = [tmp_constraint]
    evaluation["budget"] = budget
    evaluation["gt_action"] = max_combination["holdings"]
    evaluation["max_profit"] = max_combination["max_profit"]
    evaluation["max_ratio"] = max_combination["max_ratio"]
    evaluation["worst_action"] = min_combination["holdings"]
    evaluation["max_profit"] = min_combination["max_loss"]
    evaluation["max_ratio"] = min_combination["max_loss_ratio"]

    return evaluation

def evaluate_candidate(constraint, previous_result):
    instance = previous_result
    for con in constraint:
        if "candidate" in con["type"]:
            tmp_constraint = deepcopy(con)
            tmp_constraint["succeed"] = False
            break
    if tmp_constraint["type"] == "candidate_number":
        match = re.search(r'\d+', con["content"])
        num = int(match.group())
        if "less" in tmp_constraint["content"] and len(instance["instance"]) < num:
            tmp_constraint["succeed"] = True
        elif "more" in tmp_constraint["content"] and len(instance["instance"]) > num:
            tmp_constraint["succeed"] = True
    elif tmp_constraint["type"] == "candidate_individual":
        tmp_constraint["succeed"] = True
        if "except" in tmp_constraint["content"]:
            chosen = tmp_constraint["content"].split("except for ")[-1].split(".")[0].strip().split(", ")
            for s in chosen:
                for stock in instance["instance"]:
                    if type(stock) != dict:
                        continue
                    if s.lower() in stock["name"]:
                        tmp_constraint["succeed"] = False
                        break
                if tmp_constraint["succeed"] == False:
                    break
        else:
            chosen = tmp_constraint["content"].split("including ")[-1].split(".")[0].strip().split(", ")
            for s in chosen:
                escape = False
                for stock in instance["instance"]:
                    if type(stock) != dict:
                        continue
                    if s.lower() in stock["name"]:
                        escape = True
                        break
                if escape == False:
                    tmp_constraint["succeed"] = False
    elif tmp_constraint["type"] == "candidate_sector":
        chosen = tmp_constraint["content"].split("regarding ")[-1].split(".")[0].strip()
        tmp_constraint["succeed"] = True
        if "only" in tmp_constraint["content"]:
            for stock in instance["instance"]:
                if type(stock) != dict:
                    continue
                if stock["name"].upper() not in SECTOR_LIST[chosen]:
                    tmp_constraint["succeed"] = False
                    break
        else:
            for stock in instance["instance"]:
                if type(stock) != dict:
                    continue
                if stock["name"].upper() in SECTOR_LIST[chosen]:
                    tmp_constraint["succeed"] = False
                    break
    evaluation = deepcopy(instance)
    evaluation["constraint"].append(tmp_constraint)

    return evaluation

def evaluate_context(gt_options, constraint, previous_result):
    instance = previous_result
    for con in constraint:
        if "context" in con["type"]:
            tmp_constraint = deepcopy(con)
            tmp_constraint["succeed"] = True
            break
    for action in instance["instance"]:
        if type(action) != dict:
            continue
        try:
            if MAPPING[action["name"].upper()] not in gt_options:
                tmp_constraint["succeed"] = False
                break
        except:
            tmp_constraint["succeed"] = False
            break
    evaluation = deepcopy(instance)
    evaluation["constraint"].append(tmp_constraint)

    return evaluation




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default='zero_shot', choices=['zero_shot', 'dellma', 'decisionflow'])
    parser.add_argument("--constraint", type=str, default='basic', choices=['basic', 'goal', 'candidate', 'context', 'full'])
    parser.add_argument("--end_index", type=int, default=50, help='max size of test is 251.')
    parser.add_argument('--model_name', type=str, default='gpt-4o')
    args = parser.parse_args()

    with open(f"./data/condesion_{args.constraint}.json", "r") as f:
        test_data = json.load(f)

    # 최종 결과 구조 (failure / instance_result는 포함하지 않음)
    final = {
        "selection": {
            "average_profit_ratio": 0,
            "average_compliance": []
        }
    }

    # selection 전역 집계
    sel_constraint_stats = {}   # {constraint_type: {"success": x, "total": y}}
    sel_failure = {}            # {constraint_type: set([index1, index2, ...])}

    # 인스턴스 단위 집계 (overall_compliance용)
    sel_instance_total = 0          # selection 인스턴스 개수
    sel_instance_all_success = 0    # 그 중 모든 constraint 성공 인스턴스 수

    # profit은 '모든 constraint 성공' 인스턴스만 사용
    total_sel_profit = []           # selection: 모든 constraint 성공 인스턴스들의 profit_ratio
    total_nu = []

    # selection의 profit_ratio는 따로 뽑아서 extra_result.json에 저장 (성공/실패 무관 전체)
    selection_profit_ratios = []    # 각 선택별 profit_ratio
    selection_nu = []

    DONE = 0

    model_name_normalized = normalize_model_name(args.model_name)

    # -----------------------------
    # context_type 별 집계 구조
    # -----------------------------
    context_types = ["full", "text_only", "num_only"]
    ctx_stats = {
        ctype: {
            "instance_total": 0,
            "instance_all_success": 0,
            "total_profit": [],          # 모든 constraint 성공 인스턴스들의 profit_ratio
            "total_nu": [],
            "constraint_stats": {}       # {constraint_type: {"success": x, "total": y}}
        }
        for ctype in context_types
    }

    for data in test_data:
        i = data["index"]
        print(i)

        # data 안에 context_type 존재 (full / text_only / num_only)
        context_type = data["context_type"]

        try:
            with open(f"./result/{args.mode}/{args.constraint}/{model_name_normalized}/{i}/response/action_result_{i}.json", "r") as f:
                result = json.load(f)
        except:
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
        constraint = data["constraint"]
        max_combination = data["max_combination"]
        min_combination = data["min_combination"]

        save_path = f"./result/{args.mode}/{args.constraint}/{model_name_normalized}/{i}/evaluation/"
        os.makedirs(save_path, exist_ok=True)

        # 각 constraint 모드별로 generation/selection 계산
        if args.constraint == "basic":
            basic_result = evaluate_basic(
                budget, stock_price, result, constraint, max_combination, min_combination
            )
            final_result = basic_result

        elif args.constraint == "candidate":
            basic_result = evaluate_basic(
                budget, stock_price, result, constraint, max_combination, min_combination
            )
            candidate_result = evaluate_candidate(constraint, basic_result)
            final_result = candidate_result

        elif args.constraint == "context":
            gt_options = data["gt_options"]
            basic_result = evaluate_basic(
                budget, stock_price, result, constraint, max_combination, min_combination
            )
            context_result = evaluate_context(gt_options, constraint, basic_result)
            final_result = context_result

        else:  # full
            gt_options = data["gt_options"]
            basic_result = evaluate_basic(
                budget, stock_price, result, constraint, max_combination, min_combination
            )
            candidate_result = evaluate_candidate(constraint, basic_result)
            full_result = evaluate_context(gt_options, constraint, candidate_result)
            final_result = full_result

        # --- 집계 로직: selection ---
        sel_failed_types_for_case = set()

        # selection profit_ratio 기록 (instance_result 역할, 성공/실패 무관 전체)
        selection_profit_ratios.append(final_result.get("profit_ratio", 0.0))
        selection_nu.append(final_result.get("norm_utility", 0.0))

        # selection은 케이스당 인스턴스 1개라고 가정
        sel_instance_total += 1

        sel_constraints = final_result.get("constraint", [])
        sel_all_succeed = True

        for con in sel_constraints:
            ctype = con["type"]
            if ctype not in sel_constraint_stats:
                sel_constraint_stats[ctype] = {"success": 0, "total": 0}
            sel_constraint_stats[ctype]["total"] += 1
            if con.get("succeed"):
                sel_constraint_stats[ctype]["success"] += 1
            else:
                sel_all_succeed = False
                sel_failed_types_for_case.add(ctype)

        # selection에서도 모든 constraint 성공 인스턴스만 profit_ratio 집계
        if sel_all_succeed:
            sel_instance_all_success += 1
            total_sel_profit.append(final_result.get("profit_ratio", 0.0))
            total_nu.append(final_result.get("norm_utility", 0.0))

        # -------------------------------
        # context_type 별 집계 추가
        # -------------------------------
        if context_type in ctx_stats:
            ctx_bucket = ctx_stats[context_type]
            ctx_bucket["instance_total"] += 1

            for con in sel_constraints:
                ctype = con["type"]
                if ctype not in ctx_bucket["constraint_stats"]:
                    ctx_bucket["constraint_stats"][ctype] = {"success": 0, "total": 0}
                ctx_bucket["constraint_stats"][ctype]["total"] += 1
                if con.get("succeed"):
                    ctx_bucket["constraint_stats"][ctype]["success"] += 1

            if sel_all_succeed:
                ctx_bucket["instance_all_success"] += 1
                ctx_bucket["total_profit"].append(final_result.get("profit_ratio", 0.0))
                ctx_bucket["total_nu"].append(final_result.get("norm_utility", 0.0))

        # failure 기록 (기존 로직 유지)
        for ctype in sel_failed_types_for_case:
            if ctype not in sel_failure:
                sel_failure[ctype] = set()
            sel_failure[ctype].add(i)

        with open(f"{save_path}action_eval_{i}.json", "w") as f:
            json.dump(final_result, f, indent=4)

        DONE += 1
        if DONE == args.end_index:  # 원래 코드 그대로 유지
            break

    # --- 루프 종료 후 final 집계값 계산 ---

    # selection 평균 profit (모든 constraint 성공 인스턴스만)
    if len(total_sel_profit) > 0:
        final["selection"]["average_profit_ratio"] = mean(total_sel_profit)
        final["selection"]["std_profit_ratio"] = pstdev(total_sel_profit)
        final["selection"]["average_nu"] = mean(total_nu)
        final["selection"]["std_nu"] = pstdev(total_nu)
    else:
        final["selection"]["average_profit_ratio"] = 0
        final["selection"]["std_profit_ratio"] = 0
        final["selection"]["average_nu"] = 0
        final["selection"]["std_nu"] = 0

    # selection 타입별 평균 compliance (기존 방식 유지)
    sel_avg_compliance_list = []
    sel_total_success_all = 0
    sel_total_total_all = 0

    for ctype, stats in sel_constraint_stats.items():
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

    # overall_compliance: selection 인스턴스 기준 '모든 constraint 성공' 비율
    if sel_instance_total > 0:
        final["selection"]["overall_compliance"] = sel_instance_all_success / sel_instance_total
    else:
        final["selection"]["overall_compliance"] = 0

    # ----------------------------------------
    # context_type 별 결과 집계 및 final에 저장
    # ----------------------------------------
    for ctx in context_types:  # ["full", "text_only", "num_only"] 순서 보장
        bucket = ctx_stats[ctx]
        final[ctx] = {}

        # 평균 profit (모든 constraint 성공 인스턴스만)
        if len(bucket["total_profit"]) > 0:
            final[ctx]["average_profit_ratio"] = mean(bucket["total_profit"])
            final[ctx]["std_profit_ratio"] = pstdev(bucket["total_profit"])
            final[ctx]["average_nu"] = mean(bucket["total_nu"])
            final[ctx]["std_nu"] = pstdev(bucket["total_nu"])
        else:
            final[ctx]["average_profit_ratio"] = 0
            final[ctx]["std_profit_ratio"] = 0
            final[ctx]["average_nu"] = 0
            final[ctx]["std_nu"] = 0

        # constraint 타입별 평균 compliance
        avg_compliance_list = []
        for ctype, stats in bucket["constraint_stats"].items():
            total = stats["total"]
            success = stats["success"]
            avg = success / total if total > 0 else 0
            avg_compliance_list.append({
                "type": ctype,
                "average_compliance": avg
            })
        final[ctx]["average_compliance"] = avg_compliance_list

        # overall_compliance: 해당 context_type 인스턴스 중 '모든 constraint 성공' 비율
        if bucket["instance_total"] > 0:
            final[ctx]["overall_compliance"] = bucket["instance_all_success"] / bucket["instance_total"]
        else:
            final[ctx]["overall_compliance"] = 0

    # --- 파일 저장 ---

    base_dir_result = f"./result/{args.mode}/{args.constraint}/final_result/"
    base_dir_analysis = f"./result/{args.mode}/{args.constraint}/analysis/"
    os.makedirs(base_dir_result, exist_ok=True)
    os.makedirs(base_dir_analysis, exist_ok=True)

    # 1) 깔끔한 요약본만 담긴 final_result.json
    with open(os.path.join(base_dir_result, f"{model_name_normalized}_final_result.json"), "w") as f:
        json.dump(final, f, indent=4)

    # 2) failure & instance_result만 따로 extra_result.json 에 저장
    sel_failure_json = {ctype: sorted(list(indices)) for ctype, indices in sel_failure.items()}

    extra = {
        "selection_instance_result": selection_profit_ratios,  # 전체 selection profit_ratio
        "selection_failure": sel_failure_json
    }

    with open(os.path.join(base_dir_analysis, f"{model_name_normalized}_failure_analysis.json"), "w") as f:
        json.dump(extra, f, indent=4)