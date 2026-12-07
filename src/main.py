import os
import json
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio
import asyncio
from datetime import datetime
import argparse
import random

from agent.agent import ZeroshotDecisionAgent


TOTAL_COST = 0

async def process_batch(args, data):
    global TOTAL_COST
    target_date = data["target_date"]
    budget = data.get("budget", 50000)
    market_situation = data.get("market_situation", "Market information not available.")
    index = data["index"]
    condition = data["condition"]

    if args.mode == "zero_shot":
        instance = ZeroshotDecisionAgent(args, index, target_date, market_situation, budget, condition, n=1)
        input_data = data["data"]
        random.shuffle(input_data)
        instance.input_data = input_data

        action_cost = await instance.action()
        TOTAL_COST += action_cost
        print("Action cost: ", action_cost)

        return {"index": index, "action_cost": action_cost}
    elif args.mode == "sampling":
        instance = ZeroshotDecisionAgent(args, index, target_date, market_situation, budget, condition, n = args.sample_num)
        input_data = data["data"]
        random.shuffle(input_data)
        instance.input_data = input_data

        action_cost = await instance.action_sample()
        TOTAL_COST += action_cost
        print("Action cost: ", action_cost)
        return {"index": index, "action_cost": action_cost}


async def main(args):
    global TOTAL_COST
    dataset_path = os.path.join(args.test_data_path, "condesion_bench.json")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    model_name = args.model_name.split("/")[-1]
    log_path = os.path.join(args.log_path, f"{args.version}_{model_name}_test{args.start_index}_{args.end_index}.json")
    dir_index = log_path.rfind("/")
    directory = log_path[:dir_index]
    os.makedirs(directory, exist_ok=True)

    results = []
    end_index = min(args.end_index, len(data))
    for i in tqdm(range(args.start_index, end_index, args.batch_size)):
        batch = data[i : min(i + args.batch_size, end_index)]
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
    parser.add_argument("--mode", type=str, default='zero_shot', choices=['zero_shot', 'sampling'])
    parser.add_argument("--version", default='v1', choices=['v1', 'v2', 'v3'])
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--start_index", type=int, default=0, help='Set 0 to start from the first one.')
    parser.add_argument("--end_index", type=int, default=251, help='Exclusive end of the test slice.')
    parser.add_argument('--test_data_path', default='./data', help='Directory containing condesion_bench.json.')
    parser.add_argument('--log_path', type=str, default=f"./logs/inference/{datetime.now().strftime('%Y.%m.%d - %H:%M:%S')}/")
    parser.add_argument('--model_name', type=str, default='gpt-4o')
    parser.add_argument('--sample_num', type=int, default=1)
    args = parser.parse_args()

    asyncio.run(main(args))
