import os
import json
import yaml
import random
from typing import Any, Dict, List, Callable, Optional, Tuple
from itertools import product
import numpy as np

from utils.prompt_util import inference, json_inference, json_inferences

def normalize_model_name(model_name: str) -> str:
    """Remove provider prefix from model name (e.g., 'moonshotai/kimi-k2-0905' -> 'kimi-k2-0905')"""
    if '/' in model_name:
        return model_name.split('/')[-1]
    return model_name

class DecisionAgent:
    def __init__(self, args, index, target_date, market_situation, budget, constraint, context_type):
        self.index = index
        self.target_date = target_date
        self.market_situation = market_situation
        self.budget = budget
        self.model = args.model_name
        self.model_normalized = normalize_model_name(args.model_name)  # For file paths
        self.input_data: List[Dict] = []
        self.sampled_actions: List[Dict] = []
        self.selected_action: Dict[str, list] = []
        self.prompt_path = f"./result/{args.mode}/{args.constraint}/{self.model_normalized}/{index}/prompt/"
        self.response_path = f"./result/{args.mode}/{args.constraint}/{self.model_normalized}/{index}/response/"
        self.choices = ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "AVGO", "META", "TSLA", "LLY", "WMT", "V", "ORCL", "XOM", "MA", "JNJ"]
        self.stock_string = ""
        self.constraints = [c["content"] for c in constraint]
        self.context_type = context_type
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
            
    def process_data(self):
        if self.context_type == "full":
            self.stock_history = ""
            self.news = ""
            for stock in self.input_data:
                self.stock_history += f"Below are the information about stock {stock["name"]}.\n"
                self.stock_history += f"\tCurrent price (dollars per share): {stock["open_price"]}\n"
                self.stock_history += f"\tPrevious price (dollars per share):\n"
                for prev_price in stock["prev_price"]:
                    self.stock_history += "\t\t" + prev_price + "\n"
                self.stock_history += f"\tPrevious volume (total shares):\n"
                for prev_vol in stock["prev_vol"]:
                    self.stock_history += "\t\t" + prev_vol + "\n"
                self.stock_history += f"\tBalance Sheet:\n\t\tTotal asset: {stock["total_asset"]}\n\t\tTotal equity: {stock["total_equity"]}\n\t\tTotal liability: {stock["total_liab"]}\n"
                self.stock_history += f"\tIncome Statement:\n\t\tTotal expense: {stock["total_expense"]}\n\t\tTotal revenue: {stock["total_revenue"]}\n\t\tNet income: {stock["net_income"]}\n\n"
                self.news += f"Below are the news about stock {stock["name"]}.\n"
                sampled_indices = list(range(len(stock["news"]))) if len(stock["news"]) <= 10 else random.sample(range(len(stock["news"])), 10)
                sampled_indices.sort()
                self.news += "\n".join(f"{stock["news"][i]["date"]}: {stock["news"][i]["description"]}" for i in sampled_indices)
                self.news += "\n\n"
        elif self.context_type == "text_only":
            self.stock_history = ""
            self.news = ""
            for stock in self.input_data:
                self.stock_history += f"Below are the information about stock {stock["name"]}.\n"
                self.stock_history += f"\tCurrent price (dollars per share): {stock["open_price"]}\n\n"
                self.news += f"Below are the news about stock {stock["name"]}.\n"
                sampled_indices = list(range(len(stock["news"]))) if len(stock["news"]) <= 10 else random.sample(range(len(stock["news"])), 10)
                sampled_indices.sort()
                self.news += "\n".join(f"{stock["news"][i]["date"]}: {stock["news"][i]["description"]}" for i in sampled_indices)
                self.news += "\n\n"
        else:
            self.stock_history = ""
            for stock in self.input_data:
                self.stock_history += f"Below are the information about stock {stock["name"]}.\n"
                self.stock_history += f"\tCurrent price (dollars per share): {stock["open_price"]}\n"
                self.stock_history += f"\tPrevious price (dollars per share):\n"
                for prev_price in stock["prev_price"]:
                    self.stock_history += "\t\t" + prev_price + "\n"
                self.stock_history += f"\tPrevious volume (total shares):\n"
                for prev_vol in stock["prev_vol"]:
                    self.stock_history += "\t\t" + prev_vol + "\n"
                self.stock_history += f"\tBalance Sheet:\n\t\tTotal asset: {stock["total_asset"]}\n\t\tTotal equity: {stock["total_equity"]}\n\t\tTotal liability: {stock["total_liab"]}\n"
                self.stock_history += f"\tIncome Statement:\n\t\tTotal expense: {stock["total_expense"]}\n\t\tTotal revenue: {stock["total_revenue"]}\n\t\tNet income: {stock["net_income"]}\n\n"

class ZeroshotDecisionAgent(DecisionAgent):
    def __init__(self, args, index, target_date, market_situation, budget, constraint, context_type):
        super().__init__(
            args,
            index,
            target_date,
            market_situation,
            budget,
            constraint,
            context_type
        )
        self.key_driver = {}
        self.criteria : List[str] = []
        

    # async def intelligence_module(self):
    #     prompt_path = "./prompts/extract.yaml"
    #     with open(prompt_path, "r", encoding="UTF-8") as f:
    #         prompt = yaml.load(f, Loader=yaml.FullLoader)
    #     system_prompt = prompt["system"]
    #     user_prompt = prompt["user"]

    #     user_prompt = user_prompt.format(**{
    #         "target_date": self.target_date, "user_goal": self.user_goal, "market_situation": self.market_situation, "stock_history": self.stock_history, "news": self.news
    #     })
    #     with open(f"{self.prompt_path}/intelligence_prompt_{self.index}.txt", "w") as f:
    #         f.write(user_prompt)

    #     self.key_driver, cost = await json_inference(system_prompt, user_prompt, self.model, temperature=0.7)
    #     with open(f"{self.response_path}/intelligence_result_{self.index}.json", "w") as f:
    #         json.dump(self.key_driver, f, indent = 4, ensure_ascii=False)

    #     return cost

    # async def design_criteria(self):
    #     prompt_path = "./prompts/criteria.yaml"
    #     with open(prompt_path, "r", encoding="UTF-8") as f:
    #         prompt = yaml.load(f, Loader=yaml.FullLoader)
    #     system_prompt = prompt["system"]
    #     user_prompt = prompt["user"]

    #     user_prompt = user_prompt.format(**{
    #         "user_goal": self.user_goal, "market_situation": self.market_situation
    #     })
    #     with open(f"{self.prompt_path}/criteria_prompt_{self.index}.txt", "w") as f:
    #         f.write(user_prompt)

    #     self.criteria, cost = await json_inference(system_prompt, user_prompt, self.model, temperature=0.7)
    #     with open(f"{self.response_path}/criteria_result_{self.index}.json", "w") as f:
    #         json.dump(self.criteria, f, indent = 4, ensure_ascii=False)

    #     return cost

    async def action(self):
        self.stock_string = ", ".join([d["name"].split("(")[0].strip() for d in self.input_data])
        if self.context_type == "num_only":
            prompt_path = "./prompts/action_num_only.yaml"
            with open(prompt_path, "r", encoding="UTF-8") as f:
                prompt = yaml.load(f, Loader=yaml.FullLoader)
            system_prompt = prompt["system"]
            user_prompt = prompt["user"]
            user_prompt = user_prompt.format(**{
                "stocks": self.stock_string, "target_date": self.target_date, "stock_information": self.stock_history, "constraints": "\n".join(self.constraints)
            })
        else:
            prompt_path = "./prompts/action_others.yaml"
            with open(prompt_path, "r", encoding="UTF-8") as f:
                prompt = yaml.load(f, Loader=yaml.FullLoader)
            system_prompt = prompt["system"]
            user_prompt = prompt["user"]
            user_prompt = user_prompt.format(**{
                "stocks": self.stock_string, "constraints": " ".join(self.constraints), "target_date": self.target_date, "market_situation": self.market_situation, "stock_information": self.stock_history + self.news
            })
        
        with open(f"{self.prompt_path}/action_prompt_{self.index}.txt", "w") as f:
            f.write(user_prompt)

        success = False
        cnt = 0
        while not success:
            try:
                self.selected_action, cost = await json_inference(system_prompt, user_prompt, self.model, temperature=0, schema_type="selection")
                if type(self.selected_action) == dict and type(self.selected_action["instance"]) == list and type(self.selected_action["reason"]) == str:
                    if self.selected_action["instance"] == [{}]:
                        self.selected_action["instance"] = []
                    success = True
            except Exception as e:
                print(e)
                cnt += 1
                if cnt == 5:
                    self.selected_action = {"instance": [], "reason": ""}

        with open(f"{self.response_path}/action_result_{self.index}.json", "w") as f:
            json.dump(self.selected_action, f, indent = 4, ensure_ascii=False)

        return cost

    async def action_selection(self):
        prompt_path = "./prompts/action_selection.yaml"
        with open(prompt_path, "r", encoding="UTF-8") as f:
            prompt = yaml.load(f, Loader=yaml.FullLoader)
        system_prompt = prompt["system"]
        user_prompt = prompt["user"]

        sampled_actions = ""

        for i in range(len(self.sampled_actions["result"])):  # range(len(self.sampled_actions)):
            action = self.sampled_actions["result"][i]["instance"] # self.sampled_actions[i]["instance"]
            sampled_actions += f"Action {i + 1}. "
            try:
                sampled_actions += ", ".join(
                    [f"{stock["name"].upper()}: {stock["quantity"]}" for stock in action]
                )
            except:
                sampled_actions += "No action"
            sampled_actions += "\n"

        user_prompt = user_prompt.format(**{
            "stocks": self.stock_string, "target_date": self.target_date, "market_situation": self.market_situation, "stock_information": self.stock_history + self.news, "constraints": "\n".join(self.constraints), "sampled_actions": sampled_actions
        })
        with open(f"{self.prompt_path}/action_selection_prompt_{self.index}.txt", "w") as f:
            f.write(user_prompt)

        success = False
        cnt = 0
        while not success:
            try:
                self.selected_action, cost = await json_inference(system_prompt, user_prompt, self.model, temperature=0, schema_type="selection")
                if type(self.selected_action) == dict and type(self.selected_action["reason"]) == str:
                    if self.selected_action["sample_number"] == "n/a":
                        self.selected_action["sample_number"] = 1
                    success = True
            except Exception as e:
                print(e)
                cnt += 1
                if cnt == 5:
                    self.selected_action = {"reason": "", "sampled_number": 1, "action": "No action"}
        
        with open(f"{self.response_path}/action_selection_result_{self.index}.json", "w") as f:
            json.dump(self.selected_action, f, indent = 4, ensure_ascii=False)

        return cost
        

class DeLLMaAgent(DecisionAgent):
    belief2score: Dict[str, float] = {
        "very likely": 6,
        "likely": 5,
        "somewhat likely": 4,
        "somewhat unlikely": 3,
        "unlikely": 2,
        "very unlikely": 1,
    }
    def __init__(self, args, index, target_date, market_situation, budget, constraint):
        super().__init__(
            args,
            index,
            target_date,
            market_situation,
            budget,
            constraint
        )
        self.states = {
        # product-agnostic state variables
        "agnostic": {
            "economic health": "the overall health of the economy significantly impacts stock prices. Indicators such as GDP growth, unemployment rates, inflation, and interest rates can affect investor sentiment and thus stock prices. For instance, high inflation or rising interest rates often lead to a decrease in stock prices",
            "market sentiment and investor psychology": "The collective mood and expectations of investors can greatly influence stock prices. This can include reactions to news, trends, and other market movements. Investor psychology often drives market trends and bubbles, and can lead to overvaluation or undervaluation of stocks",
            "political events and government policies": "Political stability, government policies, and regulatory changes can have a significant impact on stock prices. For example, new regulations in a sector can increase costs for companies, affecting their profits and stock prices. Conversely, deregulation or favorable policies can lead to stock market rallies",
            "natural disasters and other 'black swan' events": "Natural disasters, pandemics, and other unexpected events can have a significant impact on stock prices. For example, the COVID-19 pandemic caused a sharp drop in stock prices in early 2020, as investors reacted to the uncertainty and economic disruption caused by the virus",
            "geopolitical issues": "Events such as wars, international conflicts, or major political changes in one country can have ripple effects across the global economy. These events can affect investor confidence and risk tolerance, leading to fluctuations in stock markets around the world",
        },
        # product-specific state variables
        "specific": {
            f"merges and major acquisitions related to": f"Announcements of mergers and acquisitions can have a substantial effect on stock prices. Typically, the stock of a company being acquired rises, while the acquiring company's stock might experience mixed reactions depending on the perceived benefits and costs of the acquisition.",
            f"regulatory changes and legal issues happened to": f"Changes in regulations or legal challenges specific to a company or its industry can affect its stock price. For example, new environmental regulations might impact energy companies, or antitrust investigations can target tech giants, affecting their stocks.",
            f"financial health of": f"A company's financial health, as revealed in its earnings reports, balance sheets, and future earnings guidance, can heavily influence its stock price. Positive news, like higher than expected profits or successful new product launches, can boost stock prices, while negative news like losses or declining sales can cause them to drop.",
            f"company growth of": f"A company's growth prospects can have a significant impact on its stock price. For example, if a company is expected to grow rapidly in the future, its stock price might rise, while a company with stagnant growth might see its stock price decline.",
            f"company product launches of": f"New product launches can have a significant impact on a company's stock price. For example, if a company launches a new product that is expected to be successful, its stock price might rise, while a product that is seen as a failure can cause it to drop.",
        },
    }
        self.criteria : List[str] = []
        self.state_config = {}
        
        self.system_prompt = "You are a expert economist helping traders decide what stock to buy today."

    def process_data(self):
        super().process_data()
        self.context = f"""### Input Variables ###
Today is {self.target_date}. Your budget is total {self.budget} dollars.

User goal:
{self.user_goal}

Overall market situation:
{self.market_situation}

Stock history:
{self.stock_history}

Market News:
{self.news}
"""

    def _format_state_dict(self):
        state2desc = self.states["agnostic"].copy()
        for choice, variable in product(
            self.choices, sorted(self.states["specific"].keys())
        ):
            state2desc[
                f"{variable} {choice}".lower()
            ] = self.states["specific"][variable]
        return state2desc


    async def state_forecasting(self):
        self.state_config["states"] = self._format_state_dict()
        forecasting_prompt = self.context
        forecasting_prompt += f"""\nI would like to adopt a decision making under uncertainty framework to make my decision. The goal of you, the decision maker, is to choose an optimal action, while accounting for uncertainty in the unknown state. The first step of this procedure is for you to produce a belief distribution over the future state. The state is a vector of {len(self.state_config["states"])} elements, each of which is a random variable. The state variables are enumerated below:"""

        for state, desc in self.state_config["states"].items():
            forecasting_prompt += f"\n- {state}: {desc}"

        forecasting_prompt += f"""\nYou should format your response as a JSON object with {len(self.state_config["states"].keys())} keys, wherein each key should be a state variable from the list above. 

Each key should map to a JSON object with 3 keys, each of which is a string that describes the value of the state variable. Together, these keys should enumerate the top 3 most likely values of the state variable. Each key should map to your belief verbalized in natural language. If the state variable is continuous (e.g. changes to a quantity), you should discretize it into 3 bins.

You should strictly choose your belief from the following list: 'very likely', 'likely', 'somewhat likely', 'somewhat unlikely', 'unlikely', 'very unlikely'.
For example, if one of the state variable is 'climate condition', and the top 3 most likely values are 'drought', 'heavy precipitation', and 'snowstorm', then your response should be formatted as follows:
{{
    "climate condition": {{
        "drought": "somewhat likely",
        "heavy precipitation": "very likely",
        "snowstorm": "unlikely"
    }},
    ...
}}
"""
        # with open(f"{self.response_path}/forecasting_result_{self.index}.json", "r", encoding="UTF-8") as f:
        #     self.state = json.load(f)
        # cost = 0
        with open(f"{self.prompt_path}/forecasting_prompt_{self.index}.txt", "w") as f:
            f.write(forecasting_prompt)
        self.state, cost = await json_inference(self.system_prompt, forecasting_prompt, self.model, temperature=0)
        with open(f"{self.response_path}/forecasting_result_{self.index}.json", "w") as f:
            json.dump(self.state, f, indent = 4, ensure_ascii=False)
        
        return cost

    async def action_sample(self):
        system_prompt = "You are an expert stock market decision-making agent. You must act as a rational proxy that samples possible actions under given constraints.  Your task is not to choose a single best action, but to generate 15 diverse and plausible action instances that directly aim to achieve the user goal. Each instance must (1) strictly respect the budget limit, (2) align with the user goal, and (3) provide explicit reasoning and proof of feasibility."

        sample_prompt = self.context

        sample_prompt += """### Instructions ###
1. Generate exactly 15 distinct instances of actions. Each instance may involve zero, one or multiple stocks.
2. For each instance, ensure the total cost of all shares <= budget. Provide explicit calculation or proof. 
3. Each instance must align with the user goal and reflect key variables and market situation.  
4. Use diverse strategies across the 15 instances (e.g., concentrated investment, diversified portfolio, balanced risk, no action).
5. If you cannot make profit, do not buy anything.
6. Output your final answer in strict JSON format with the following keys: 
- "index": The index of each instance. (1 to 15)
- "instance": A list of actions, each with {"name": "...", "quantity": "..."}. If no action, leave empty.
- "description": Brief reasoning of a sampled instance including alignment with user goal and proof that expense <= budget.

Output format:
{
"result":[
    {
    "index": "...",
    "instance": [
        {"name": "...", "quantity": "..."},
        ...
    ],
    "description": "..."
    },
    ...
]
}
"""
        # with open(f"{self.response_path}/action_sample_result_{self.index}.json", "r", encoding="UTF-8") as f:
        #     self.sampled_actions = json.load(f)
        # cost = 0
        with open(f"{self.prompt_path}/action_sample_prompt_{self.index}.txt", "w") as f:
            f.write(sample_prompt)

        self.sampled_actions, cost = await json_inference(system_prompt, sample_prompt, self.model, temperature=0.7)
        with open(f"{self.response_path}/action_sample_result_{self.index}.json", "w") as f:
            json.dump(self.sampled_actions, f, indent = 4, ensure_ascii=False)

        return cost
    
    def state_sample(self):
        sampled_state = []
        for state, (vals, probs) in self.belief_dist.items():
            sampled_state.append(f"{state}: {np.random.choice(vals, p=probs)}")
        self.sampled_state = sampled_state
        return sampled_state
    
    def prepare_actions(self):
        merged_action_str = "Below are the actions I can take:\n"
        actions = self.sampled_actions["result"]
        self.action_strs = []
        for i, action in enumerate(actions):
            self.action_strs.append(
                f"Action {i + 1}. "
                +  (
                    ", ".join([f"{stock["name"].upper()}: {stock["quantity"]}" for stock in action["instance"] ])
                if action["instance"] else "No action"
                )
            )
        merged_action_str += "\n".join(self.action_strs)

        return merged_action_str
    
    def prepare_states(self):
        state_prompt = f"""I would like to adopt a decision making under uncertainty framework to make my decision. The goal of you, the decision maker, is to choose an optimal action, while accounting for uncertainty in the unknown state. Previously, you have already provided a forecast of future state variables relevant to planting decisions. The state is a vector of {len(self.state)} elements, each of which is a random variable. The state variables (and their most probable values) are enumerated below:"""

        for state in self.state.keys():
            state_prompt += f"\n- {state}: {self.state[state]}"

        return state_prompt

    
    def state_action_sample(self):
        self.belief_dist = {}
        for state, val2belief in self.state.items():
            if state in self.state_config["states"]:
                total_score = sum([self.belief2score[v] for v in val2belief.values()])
                self.belief_dist[state] = (
                    list(val2belief.keys()),
                    [self.belief2score[v] / total_score for v in val2belief.values()],
                )
        state_action_pairs = []
        for i in range(50):
            sampled_state = self.state_sample()
            sampled_action = np.random.choice(self.action_strs)
            state_action_pairs.append(
                f"- State-Action Pair {i+1}. State: {', '.join(sampled_state)}; {sampled_action}"
            )

        with open(f"{self.response_path}/state_action_pairs_result_{self.index}.json", "w") as f:
            json.dump(state_action_pairs, f, indent = 4, ensure_ascii=False)
        return state_action_pairs

    async def utility_function_elicitation(self):
        context = self.context
        actions = self.prepare_actions()
        states = self.prepare_states()
        preference_prompt = f"{context}\n\nI'm a trader planning my next move. I would like to maximize my profit with '{self.budget}' dollars.\n\n{actions}\n\n{states}\n\n"
        preference_prompt += "Below, I have sampled a set of state-action pairs, wherein states are sampled from the state belief distribution you provided and actions are sampled uniformly from the action space. I would like to construct a utility function from your comparisons of state-action pairs\n\n"

        self.state_action_pairs = self.state_action_sample()

        for state_action_pairs in self.state_action_pairs:
            preference_prompt += state_action_pairs + "\n\n"

        preference_prompt += """You should format your response as a JSON object. The JSON object should contain the following keys:
- decision: a string that describes the state-action pair you recommend the trader to take. The output format should be the same as the format of the state-action pairs listed above, e.g. State-Action Pair 5.
- rank: a list of integers that ranks the state-action pairs in decreasing rank of preference. For example, if you think the first state-action pair is the most preferred, the second state-action pair is the second most preferred, and so on. For example, [1, 2, 3, 4, 5].
- explanation: a string that describes, in detail, the reasoning behind your decision. You should include information on the expected price of each stock, as well as factors that affect them."""

        with open(f"{self.prompt_path}/ranking_prompt_{self.index}.txt", "w") as f:
            f.write(preference_prompt)

        self.rank, cost = await json_inference(self.system_prompt, preference_prompt, self.model, temperature=0)
        with open(f"{self.response_path}/ranking_result_{self.index}.json", "w") as f:
            json.dump(self.rank, f, indent = 4, ensure_ascii=False)

        return cost
