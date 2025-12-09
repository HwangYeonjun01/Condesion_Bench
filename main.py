import os
import json
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio
import asyncio
from datetime import datetime
import argparse
import random

from agent.agent import ZeroshotDecisionAgent, DeLLMaAgent


TOTAL_COST = 0

async def process_batch(args, data):
    global TOTAL_COST
    target_date = data["target_date"]
    budget = data.get("budget", 50000)
    market_situation = data.get("market_situation", "Market information not available.")
    index = data["index"]
    constraint = data["constraint"]
    context_type = data.get("context_type", "")

    if args.mode == "zero_shot":
        instance = ZeroshotDecisionAgent(args, index, target_date, market_situation, budget, constraint, context_type)
        input_data = data["data"]
        random.shuffle(input_data)
        instance.input_data = input_data

        instance.process_data()
        # intelligence_cost = await instance.intelligence_module()
        # TOTAL_COST += intelligence_cost
        # print("Intelligence cost: ", intelligence_cost)

        action_cost = await instance.action()
        TOTAL_COST += action_cost
        print("Action sampling cost: ", action_cost)

        # criteria_cost = await instance.design_criteria()
        # TOTAL_COST += criteria_cost
        # print("Criteria cost: ", criteria_cost)

        # selection_cost = await instance.action_selection()
        # TOTAL_COST += selection_cost
        # print("Choice cost: ", selection_cost)


        return {"index": index, "action_cost": action_cost}
    elif args.mode == "dellma":
        instance = DeLLMaAgent(args, index, target_date, market_situation, holdings, budget, total_profit)
        instance.input_data = data["data"]

        instance.process_data()
        forecasting_cost = await instance.state_forecasting()
        TOTAL_COST += forecasting_cost
        print("Forecasting cost: ", forecasting_cost)

        generation_cost = await instance.action_generation()
        TOTAL_COST += generation_cost
        print("Action sampling cost: ", generation_cost)

        ranking_cost = await instance.utility_function_elicitation()
        TOTAL_COST += ranking_cost
        print("Ranking cost: ", ranking_cost)

        return {"index": index, "forecasting_cost": forecasting_cost, "generation_cost": generation_cost, "ranking_cost": ranking_cost}


async def main(args):
    global TOTAL_COST
    args.test_data_path = args.test_data_path + f"condesion_{args.constraint}.json"
    with open(args.test_data_path, "r") as f:
        data = json.load(f)
    log_path = args.log_path + args.constraint + "_" + args.model_name + "_test" + str(args.end_index - args.start_index) + ".json"
    dir_index = log_path.rfind("/")
    directory = log_path[:dir_index]
    os.makedirs(directory, exist_ok=True)

    results = []
    for i in tqdm(range(args.start_index, args.end_index, args.batch_size)):
        batch = data[i : i + args.batch_size]
        tasks = [process_batch(args, data) for data in batch]
        batch_results = await tqdm_asyncio.gather(*tasks)
        results.extend(batch_results)
        print("Total cost: ", TOTAL_COST)
    final_result = {"total_cost": TOTAL_COST}
    final_result["instance_cost"] = results
    with open(log_path, "w", encoding='UTF-8') as f:
        json.dump(final_result, f, indent=4, ensure_ascii=False) 

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default='zero_shot', choices=['zero_shot', 'dellma', 'decisionflow'])
    parser.add_argument("--constraint", type=str, default='basic', choices=['basic', 'goal', 'candidate', 'context', 'full'])
    parser.add_argument("--batch_size", type=int, default=25)
    parser.add_argument("--start_index", type=int, default=50, help='Set 0 to start from the first one.')
    parser.add_argument("--end_index", type=int, default=50, help='max size of test is 251 for basic, 1255 for context and 753 for the others.')
    parser.add_argument('--test_data_path', type=str, default='./data/test_data.json')
    parser.add_argument('--log_path', type=str, default=f"./logs/{datetime.now().strftime('%Y.%m.%d - %H:%M:%S')}/")
    parser.add_argument('--model_name', type=str, default='gpt-4o')
    args = parser.parse_args()

    asyncio.run(main(args))