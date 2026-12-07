"""
Scenario Generation Script

This script generates prompts from stock trading scenario data.
Same logic as in agent.py for prompt generation.

Usage:
    python scenario_generation.py \\
        --input_file ./data/condesion_bench.json \\
        --output_dir ./prompts \\
        --version v1 \\
        --start_index 0 \\
        --end_index 251 \\
        --context_type full
"""

import os
import json
import yaml
import random
import argparse
from typing import List, Dict
from tqdm import tqdm


def process_data(input_data: List[Dict], context_type: str = "full") -> tuple:
    """
    Process stock data to generate stock information and news strings.
    
    Args:
        input_data: stock data list
        context_type: context type ("full", "text_only", or other)
    
    Returns:
        tuple: (stock_history, news) string tuple
    """
    stock_history = ""
    news = ""
    
    if context_type == "full":
        for stock in input_data:
            # generate stock information
            stock_history += f"Below are the information about stock {stock['name']}.\n"
            stock_history += f"\tCurrent price (dollars per share): {stock['open_price']}\n"
            stock_history += f"\tPrevious price (dollars per share):\n"
            for prev_price in stock.get("prev_price", []):
                stock_history += "\t\t" + prev_price + "\n"
            stock_history += f"\tPrevious volume (total shares):\n"
            for prev_vol in stock.get("prev_vol", []):
                stock_history += "\t\t" + prev_vol + "\n"
            stock_history += f"\tBalance Sheet:\n"
            stock_history += f"\t\tTotal asset: {stock.get('total_asset', 0)}\n"
            stock_history += f"\t\tTotal equity: {stock.get('total_equity', 0)}\n"
            stock_history += f"\t\tTotal liability: {stock.get('total_liab', 0)}\n"
            stock_history += f"\tIncome Statement:\n"
            stock_history += f"\t\tTotal expense: {stock.get('total_expense', 0)}\n"
            stock_history += f"\t\tTotal revenue: {stock.get('total_revenue', 0)}\n"
            stock_history += f"\t\tNet income: {stock.get('net_income', 0)}\n\n"
            
            # generate news information
            news += f"Below are the news about stock {stock['name']}.\n"
            stock_news = stock.get("news", [])
            sampled_indices = list(range(len(stock_news))) if len(stock_news) <= 10 \
                else random.sample(range(len(stock_news)), 10)
            sampled_indices.sort()
            news += "\n".join(f"{stock_news[i]['date']}: {stock_news[i]['description']}" 
                            for i in sampled_indices)
            news += "\n\n"
            
    elif context_type == "text_only":
        for stock in input_data:
            stock_history += f"Below are the information about stock {stock['name']}.\n"
            stock_history += f"\tCurrent price (dollars per share): {stock['open_price']}\n\n"
            
            news += f"Below are the news about stock {stock['name']}.\n"
            stock_news = stock.get("news", [])
            sampled_indices = list(range(len(stock_news))) if len(stock_news) <= 10 \
                else random.sample(range(len(stock_news)), 10)
            sampled_indices.sort()
            news += "\n".join(f"{stock_news[i]['date']}: {stock_news[i]['description']}" 
                            for i in sampled_indices)
            news += "\n\n"
    else:
        # default mode (no news)
        for stock in input_data:
            stock_history += f"Below are the information about stock {stock['name']}.\n"
            stock_history += f"\tCurrent price (dollars per share): {stock['open_price']}\n"
            stock_history += f"\tPrevious price (dollars per share):\n"
            for prev_price in stock.get("prev_price", []):
                stock_history += "\t\t" + prev_price + "\n"
            stock_history += f"\tPrevious volume (total shares):\n"
            for prev_vol in stock.get("prev_vol", []):
                stock_history += "\t\t" + prev_vol + "\n"
            stock_history += f"\tBalance Sheet:\n"
            stock_history += f"\t\tTotal asset: {stock.get('total_asset', 0)}\n"
            stock_history += f"\t\tTotal equity: {stock.get('total_equity', 0)}\n"
            stock_history += f"\t\tTotal liability: {stock.get('total_liab', 0)}\n"
            stock_history += f"\tIncome Statement:\n"
            stock_history += f"\t\tTotal expense: {stock.get('total_expense', 0)}\n"
            stock_history += f"\t\tTotal revenue: {stock.get('total_revenue', 0)}\n"
            stock_history += f"\t\tNet income: {stock.get('net_income', 0)}\n\n"
    
    return stock_history, news


def generate_stock_string(input_data: List[Dict]) -> str:
    """
    Generate a list of stock names.
    
    Args:
        input_data: stock data list
    
    Returns:
        str: comma separated string of stock names
    """
    stock_names = [d["name"].split("(")[0].strip() for d in input_data]
    return ", ".join(stock_names)


def generate_prompt(
    input_data: List[Dict],
    target_date: str,
    market_situation: str,
    constraints: List[Dict],
    context_type: str = "full",
    template_path: str = "./prompts/action_generation.yaml"
) -> str:
    """
    Generate a prompt.
    
    Args:
        input_data: stock data list
        target_date: target date
        market_situation: market situation
        constraints: constraint list
        context_type: context type
        template_path: template file path
    
    Returns:
        str: generated prompt string
    """
    # 1. process data
    stock_history, news = process_data(input_data, context_type)
    
    # 2. generate stock name list
    stock_string = generate_stock_string(input_data)
    
    # 3. generate constraint string
    constraints_str = " ".join([c.get("content", "") for c in constraints])
    
    # 4. read template
    with open(template_path, "r", encoding="UTF-8") as f:
        prompt_template = yaml.load(f, Loader=yaml.FullLoader)
    
    user_prompt_template = prompt_template["user"]
    
    # 5. insert data into template
    user_prompt = user_prompt_template.format(
        stocks=stock_string,
        target_date=target_date,
        market_situation=market_situation,
        stock_information=stock_history + news,
        constraints=constraints_str
    )
    
    return user_prompt


def main():
    parser = argparse.ArgumentParser(description="Generate prompts from scenario data")
    parser.add_argument("--input_file", default="./data/condesion_bench.json")
    parser.add_argument("--output_dir", default="./prompts")
    parser.add_argument("--version", type=str, default="v1",
                       help="Version name for output directory (default: v1)")
    parser.add_argument("--start_index", type=int, default=0,
                       help="Start index (default: 0)")
    parser.add_argument("--end_index", type=int, default=251,
                       help="End index (default: 251)")
    parser.add_argument("--context_type", type=str, default="full",
                       choices=["full", "text_only", ""],
                       help="Context type (default: full)")
    parser.add_argument("--template_path", default="./prompts/action_generation.yaml")
    parser.add_argument("--shuffle", action="store_true",
                       help="Shuffle stock order (default: False)")
    
    args = parser.parse_args()
    
    # create output directory
    output_dir = os.path.join(args.output_dir, args.version)
    os.makedirs(output_dir, exist_ok=True)
    
    # load data
    print(f"Loading data from {args.input_file}...")
    with open(args.input_file, "r", encoding="UTF-8") as f:
        data = json.load(f)
    
    print(f"Total instances: {len(data)}")
    print(f"Processing indices {args.start_index} to {args.end_index}...")
    
    # generate prompt for each instance
    for i in tqdm(range(args.start_index, min(args.end_index, len(data)))):
        instance = data[i]
        
        # extract data
        target_date = instance.get("target_date", "")
        market_situation = instance.get("market_situation", "Market information not available.")
        constraints = instance.get("condition", instance.get("constraint", []))
        input_data = instance.get("data", [])
        
        # shuffle stock order (optional)
        if args.shuffle:
            random.shuffle(input_data)
        
        # generate prompt
        try:
            prompt = generate_prompt(
                input_data=input_data,
                target_date=target_date,
                market_situation=market_situation,
                constraints=constraints,
                context_type=args.context_type,
                template_path=args.template_path
            )
            
            # save file
            output_path = os.path.join(output_dir, f"{instance.get('index', i)}.txt")
            with open(output_path, "w", encoding="UTF-8") as f:
                f.write(prompt)
                
        except Exception as e:
            print(f"Error processing index {i}: {e}")
            continue
    
    print(f"\nCompleted! Generated prompts saved to {output_dir}")
    print(f"Total files: {len(os.listdir(output_dir))}")


if __name__ == "__main__":
    main()

