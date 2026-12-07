import os
import json
import yaml
import random
from typing import Any, Dict, List, Callable, Optional, Tuple
from itertools import product
import numpy as np

from utils.prompt_util import json_inference, json_inference_generation

def normalize_model_name(model_name: str) -> str:
    """Remove provider prefix from model name (e.g., 'moonshotai/kimi-k2-0905' -> 'kimi-k2-0905')"""
    if '/' in model_name:
        return model_name.split('/')[-1]
    return model_name

class DecisionAgent:
    def __init__(self, args, index, target_date, market_situation, budget, constraint, n = 1):
        self.index = index
        self.target_date = target_date
        self.market_situation = market_situation
        self.budget = budget
        self.model = args.model_name
        self.model_normalized = normalize_model_name(args.model_name)  # For file paths
        self.input_data: List[Dict] = []
        self.sampled_actions: List[Dict] = []
        self.selected_action: Dict[str, list] = []
        self.version = args.version
        self.prompt_path = f"./result/{args.mode}/{args.version}/{self.model_normalized}/{index}/prompt/"
        self.response_path = f"./result/{args.mode}/{args.version}/{self.model_normalized}/{index}/response/"
        self.sample_path = f"./result/zero_shot/{args.version}/action_list/actions.json"
        self.choices = ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "AVGO", "META", "TSLA", "LLY", "WMT", "V", "ORCL", "XOM", "MA", "JNJ"]
        self.stock_string = ""
        self.constraints = [c["content"] for c in constraint]
        self.sample_number = n
        self.mapping = {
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
        os.makedirs(self.prompt_path, exist_ok=True)
        os.makedirs(self.response_path, exist_ok=True)

class ZeroshotDecisionAgent(DecisionAgent):
    def __init__(self, args, index, target_date, market_situation, budget, constraint, n):
        super().__init__(
            args,
            index,
            target_date,
            market_situation,
            budget,
            constraint,
            n
        )
        
    async def action(self):
        system_prompt_path = "./prompts/action_generation.yaml"
        user_prompt_path = f"./prompts/{self.version}/{self.index}.txt"
        with open(system_prompt_path, "r", encoding="UTF-8") as f:
            system_prompt = yaml.load(f, Loader=yaml.FullLoader)["system"]
        with open(user_prompt_path, "r", encoding="UTF-8") as f:
            user_prompt = f.read()
        
        with open(f"{self.prompt_path}/action_prompt_{self.index}.txt", "w") as f:
            f.write(user_prompt)
        
        success = False
        cnt = 0

        while not success:
            try:
                self.selected_action, cost = await json_inference(system_prompt, user_prompt, self.model, temperature=0, schema_type="selection")
                if type(self.selected_action) == dict and type(self.selected_action["instance"]) == list:
                    if self.selected_action["instance"] == [{}]:
                        self.selected_action["instance"] = []
                    success = True
            except Exception as e:
                print(e)
                self.selected_action = {"instance": []}

        with open(f"{self.response_path}/action_result_{self.index}.json", "w") as f:
            json.dump(self.selected_action, f, indent = 4, ensure_ascii=False)

        return cost
    
    async def action_sample(self):
        self.stock_string = ", ".join([d["name"].split("(")[0].strip() for d in self.input_data])
        prompt_path = "./prompts/action_sample.yaml"
        user_prompt_path = f"./prompts/{self.version}/{self.index}.txt"

        with open(prompt_path, "r", encoding="UTF-8") as f:
            prompt = yaml.load(f, Loader=yaml.FullLoader)
        system_prompt = prompt["system"].format(sample_num=self.sample_number)
        with open(user_prompt_path, "r", encoding="UTF-8") as f:
            user_prompt = f.read()
        user_prompt += "\n\n" + prompt["user"].format(sample_num=self.sample_number)
        sample_prompt_path = self.prompt_path + "/sample" + str(self.sample_number) + "/"
        sample_result_path = self.response_path + "/sample" + str(self.sample_number) + "/"

        os.makedirs(sample_prompt_path, exist_ok=True)
        os.makedirs(sample_result_path, exist_ok=True)

        with open(f"{sample_prompt_path}/sample_prompt_{self.index}.txt", "w") as f:
            f.write(user_prompt)
        
        success = False
        cnt = 0
        
        while not success:
            try:
                self.sampled_action, cost = await json_inference_generation(system_prompt, user_prompt, self.model, temperature=0.7, schema_type="generation", n=self.sample_number)
                if len(self.sampled_action["result"]) == self.sample_number and type(self.sampled_action["result"][0]["instance"]) == list:
                    for i in range(len(self.sampled_action["result"])):
                        if self.sampled_action["result"][i]["instance"] == [{}]:
                            self.sampled_action["result"][i]["instance"] = []
                    success = True
            except Exception as e:
                print(e)
                self.sampled_action = {"result": []}
                self.sampled_action["result"] = [{"index": i, "instance": []} for i in range(1, self.sample_number+1)]

        with open(f"{sample_result_path}/sample_result_{self.index}.json", "w") as f:
            json.dump(self.sampled_action, f, indent = 4, ensure_ascii=False)

        return cost
