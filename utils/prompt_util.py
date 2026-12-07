import yaml
import os
from functools import lru_cache
from openai import AsyncOpenAI
import json
import re

@lru_cache(maxsize=2)
def provider_client(provider: str):
    key_name = f"{provider.upper()}_API_KEY"
    api_key = os.environ.get(key_name)
    if not api_key and os.path.isfile("./conf.d/config.yaml"):
        with open("./conf.d/config.yaml", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        api_key = config.get(provider, {}).get("key")
    if not api_key or api_key == "<your_api_key>":
        raise SystemExit(f"Set {key_name} before running inference.")
    if provider == "openrouter":
        return AsyncOpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    return AsyncOpenAI(api_key=api_key)

def get_client(model: str):
    """Return appropriate client based on model name"""
    # OpenAI models - use OpenAI client
    if model.startswith("gpt-") or model.startswith("o4-") or model.startswith("o3"):
        return provider_client("openai")
    
    # All other models (Claude, Gemini, open-source) - use OpenRouter
    else:
        return provider_client("openrouter")

def supports_json_schema(model: str) -> bool:
    """Check if model supports json_schema format"""
    # Models that don't support json_schema (use json_object instead)
    no_json_schema_models = [
        "qwen/qwen3-0.6b-04-28",
        "qwen/qwen3-1.7b",
        "qwen/qwen3-8b",
        "qwen/qwen3-14b",
        "qwen/qwen3-32b",
    ]
    
    # OpenAI models use json_object
    if model.startswith("gpt-") or model.startswith("o4-") or model.startswith("o3"):
        return False
    
    # Check if model is in the no_json_schema list
    return model not in no_json_schema_models

def calculate_cost(input_tokens: int, output_tokens: int, model_name: str):
    if model_name == "gpt-4o":
        input_cost = (input_tokens / 1_000_000) * 2.50
        output_cost = (output_tokens / 1_000_000) * 10.00
    elif model_name == "gpt-4o-mini":
        input_cost = (input_tokens / 1_000_000) * 0.15
        output_cost = (output_tokens / 1_000_000) * 0.60
    elif model_name == "gpt-3.5-turbo":
        input_cost = (input_tokens / 1_000_000) * 0.5
        output_cost = (output_tokens / 1_000_000) * 1.5
    elif model_name == "gpt-5":
        input_cost = (input_tokens / 1_000_000) * 1.25
        output_cost = (output_tokens / 1_000_000) * 10.00
    elif model_name == "gpt-5-mini":
        input_cost = (input_tokens / 1_000_000) * 0.25
        output_cost = (output_tokens / 1_000_000) * 2.00
    elif model_name == "gpt-5-nano":
        input_cost = (input_tokens / 1_000_000) * 0.05
        output_cost = (output_tokens / 1_000_000) * 0.40
    elif model_name == "o3":
        input_cost = (input_tokens / 1_000_000) * 2.0
        output_cost = (output_tokens / 1_000_000) * 8.0
    elif model_name == "o4-mini":
        input_cost = (input_tokens / 1_000_000) * 1.1
        output_cost = (output_tokens / 1_000_000) * 4.4
    elif model_name == "gpt-4.1":
        input_cost = (input_tokens / 1_000_000) * 2.00
        output_cost = (output_tokens / 1_000_000) * 8.00
    elif model_name == "gpt-4.1-mini":
        input_cost = (input_tokens / 1_000_000) * 0.40
        output_cost = (output_tokens / 1_000_000) * 1.60
    elif model_name == "gpt-4.1-nano":
        input_cost = (input_tokens / 1_000_000) * 0.10
        output_cost = (output_tokens / 1_000_000) * 0.40
    

    # Claude models
    elif model_name == "anthropic/claude-opus-4.1":
        input_cost = (input_tokens / 1_000_000) * 15.00
        output_cost = (output_tokens / 1_000_000) * 75.00
    elif model_name == "anthropic/claude-sonnet-4.5":
        input_cost = (input_tokens / 1_000_000) * 3.00
        output_cost = (output_tokens / 1_000_000) * 15.00
    elif model_name == "anthropic/claude-haiku-4.5":
        input_cost = (input_tokens / 1_000_000) * 1.00
        output_cost = (output_tokens / 1_000_000) * 5.00
    elif model_name == "anthropic/claude-sonnet-4":
        input_cost = (input_tokens / 1_000_000) * 3.00
        output_cost = (output_tokens / 1_000_000) * 15.00
    elif model_name == "anthropic/claude-3.5-haiku":
        input_cost = (input_tokens / 1_000_000) * 0.8
        output_cost = (output_tokens / 1_000_000) * 4
    elif model_name == "anthropic/claude-3.5-sonnet":
        input_cost = (input_tokens / 1_000_000) * 6
        output_cost = (output_tokens / 1_000_000) * 30
    
    # Gemini models
    elif model_name == "google/gemini-3-pro-preview":
        input_cost = (input_tokens / 1_000_000) * 2.00
        output_cost = (output_tokens / 1_000_000) * 12.00
    elif model_name == "google/gemini-2.5-flash":
        input_cost = (input_tokens / 1_000_000) * 0.3
        output_cost = (output_tokens / 1_000_000) * 2.50
    elif model_name == "google/gemini-2.5-pro":
        input_cost = (input_tokens / 1_000_000) * 1.25
        output_cost = (output_tokens / 1_000_000) * 10.00
    elif model_name == "google/gemini-2.0-flash-lite-001":
        input_cost = (input_tokens / 1_000_000) * 0.075
        output_cost = (output_tokens / 1_000_000) * 0.3
    elif model_name == "google/gemini-2.0-flash-001":
        input_cost = (input_tokens / 1_000_000) * 0.1
        output_cost = (output_tokens / 1_000_000) * 0.4

    #Open-source models
    elif model_name == "meta-llama/llama-4-maverick":
        input_cost = (input_tokens / 1_000_000) * 0.15
        output_cost = (output_tokens / 1_000_000) * 0.60

    elif model_name == "meta-llama/llama-3.3-70b-instruct":
        input_cost = (input_tokens / 1_000_000) * 0.13
        output_cost = (output_tokens / 1_000_000) * 0.38

    elif model_name == "meta-llama/llama-3.1-8b-instruct":
        input_cost = (input_tokens / 1_000_000) * 0.02
        output_cost = (output_tokens / 1_000_000) * 0.03
    
    elif model_name == "qwen/qwen3-vl-235b-a22b-instruct":
        input_cost = (input_tokens / 1_000_000) * 0.21
        output_cost = (output_tokens / 1_000_000) * 1.90
    
    elif model_name == "qwen/qwen3-vl-235b-a22b-thinking":
        input_cost = (input_tokens / 1_000_000) * 0.30
        output_cost = (output_tokens / 1_000_000) * 1.20

    elif model_name == "moonshotai/kimi-k2-0905":
        input_cost = (input_tokens / 1_000_000) * 0.39
        output_cost = (output_tokens / 1_000_000) * 1.90
    
    elif model_name == "x-ai/grok-4.1-fast":
        input_cost = (input_tokens / 1_000_000) * 0.0
        output_cost = (output_tokens / 1_000_000) * 0.0
    
    elif model_name == "openai/gpt-oss-20b":
        input_cost = (input_tokens / 1_000_000) * 0.03
        output_cost = (output_tokens / 1_000_000) * 0.14
    
    elif model_name == "openai/gpt-oss-120b":
        input_cost = (input_tokens / 1_000_000) * 0.04
        output_cost = (output_tokens / 1_000_000) * 0.19
    
    elif model_name == "qwen/qwen-2.5-72b-instruct":
        input_cost = (input_tokens / 1_000_000) * 0.12
        output_cost = (output_tokens / 1_000_000) * 0.39
    
    elif model_name == "qwen/qwen-2.5-32b-instruct":
        input_cost = (input_tokens / 1_000_000) * 0.03
        output_cost = (output_tokens / 1_000_000) * 0.14
    
    elif model_name == "mistralai/mistral-large":
        input_cost = (input_tokens / 1_000_000) * 2.00
        output_cost = (output_tokens / 1_000_000) * 6.00
    
    elif model_name == "mistralai/mistral-small-3.2-24b-instruct":
        input_cost = (input_tokens / 1_000_000) * 0.06
        output_cost = (output_tokens / 1_000_000) * 0.18
    
    elif model_name == "qwen/qwen-2.5-7b-instruct":
        input_cost = (input_tokens / 1_000_000) * 0.04
        output_cost = (output_tokens / 1_000_000) * 0.10
    
    elif model_name == "qwen/qwen-2.5-72b-instruct":
        input_cost = (input_tokens / 1_000_000) * 0.12
        output_cost = (output_tokens / 1_000_000) * 0.39
    
    elif model_name == "anthropic/claude-sonnet-4.5":#
        input_cost = (input_tokens / 1_000_000) * 3.00
        output_cost = (output_tokens / 1_000_000) * 15.00

    elif model_name == "anthropic/claude-haiku-4.5":#
        input_cost = (input_tokens / 1_000_000) * 1.00
        output_cost = (output_tokens / 1_000_000) * 5.00

    elif model_name == "deepseek/deepseek-r1": #
        input_cost = (input_tokens / 1_000_000) * 0.70
        output_cost = (output_tokens / 1_000_000) * 2.40
    
    elif model_name == "deepseek/deepseek-chat":
        input_cost = (input_tokens / 1_000_000) * 0.3
        output_cost = (output_tokens / 1_000_000) * 1.20
    
    elif model_name == "x-ai/grok-4-fast": #
        input_cost = (input_tokens / 1_000_000) * 0.2
        output_cost = (output_tokens / 1_000_000) * 0.5

    elif model_name == "x-ai/grok-4":
        input_cost = (input_tokens / 1_000_000) * 3
        output_cost = (output_tokens / 1_000_000) * 15
    
    elif model_name == "google/gemini-2.5-pro":#
        input_cost = (input_tokens / 1_000_000) * 1.25
        output_cost = (output_tokens / 1_000_000) * 10.00
    
    elif model_name == "google/gemini-2.5-flash":#
        input_cost = (input_tokens / 1_000_000) * 0.3
        output_cost = (output_tokens / 1_000_000) * 2.50
    
    elif model_name == "amazon/nova-pro-v1":
        input_cost = (input_tokens / 1_000_000) * 0.80
        output_cost = (output_tokens / 1_000_000) * 3.20
    
    elif model_name == "amazon/nova-lite-v1":
        input_cost = (input_tokens / 1_000_000) * 0.06
        output_cost = (output_tokens / 1_000_000) * 0.24
    

    # Qwen3 models (2025 pricing from OpenRouter)
    elif model_name == "qwen/qwen3-0.6b-04-28":
        input_cost = (input_tokens / 1_000_000) * 0.01
        output_cost = (output_tokens / 1_000_000) * 0.02
    
    elif model_name == "qwen/qwen3-1.7b":
        input_cost = (input_tokens / 1_000_000) * 0.015
        output_cost = (output_tokens / 1_000_000) * 0.03
    
    elif model_name == "qwen/qwen3-8b":
        input_cost = (input_tokens / 1_000_000) * 0.04
        output_cost = (output_tokens / 1_000_000) * 0.10
    
    elif model_name == "qwen/qwen3-14b":
        input_cost = (input_tokens / 1_000_000) * 0.06
        output_cost = (output_tokens / 1_000_000) * 0.15
    
    elif model_name == "qwen/qwen3-32b":
        input_cost = (input_tokens / 1_000_000) * 0.03
        output_cost = (output_tokens / 1_000_000) * 0.14
    

    total_cost = (input_cost + output_cost)

    return total_cost

async def inference(
    system_prompt: str,
    user_prompt: str,
    model: str,
    temperature: float = 0.0,
):
    client = get_client(model)
    success = False

    while not success:
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
            )
            success = True
        except Exception as e:
            print(e)
            response = None

    if response is None or not hasattr(response, 'usage') or response.usage is None:
        print("Response is None or invalid")
        return "", 0.0

    try:
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        total_cost = calculate_cost(input_tokens, output_tokens, model)
        response = response.choices[0].message.content
    except Exception as e:
        print(e)
        response = ""
        total_cost = 0.0

    return response, total_cost

def get_json_schema(schema_type: str = "auto", n = 1):
    """Get JSON schema based on schema type. If 'auto', tries to detect from prompt."""
    # Action generation schema
    action_generation_schema = {
        "type": "object",
        "properties": {
            "result": {
                "type": "array",
                "minItems": n,
                "maxItems": n,
                "items": {
                    "type": "object",
                    "properties": {
                        "index": {
                            "type": "string",
                            "description": f"The index of each instance (1 to {n})"
                        },
                        "instance": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {
                                        "type": "string",
                                        "description": "Stock symbol"
                                    },
                                    "quantity": {
                                        "type": "string",
                                        "description": "The number of shares"
                                    }
                                },
                                "required": ["name", "quantity"],
                                "additionalProperties": False
                            }
                        }
                    },
                    "required": ["index", "instance"],
                    "additionalProperties": False
                }
            }
        },
        "required": ["result"],
        "additionalProperties": False
    }
    
    # Action selection schema
    action_selection_schema = {
        "type": "object",
        "properties": {
            # "reason": {
            #     "type": "string",
            #     "description": "The reason of your selection"
            # },
            "instance": {
                "type": "array",
                "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string",
                                    "description": "Stock symbol"
                                },
                                "quantity": {
                                    "type": "string",
                                    "description": "The number of shares"
                                }
                            },
                            "required": ["name", "quantity"],
                            "additionalProperties": False
                        }
            }
        },
        #"required": ["reason", "instance"],
        "required": ["instance"],
        "additionalProperties": False
    }

    action_selection_schema2 = {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "The reason of your selection"
            },
            "instance": {
                "type": "array",
                "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string",
                                    "description": "Stock symbol"
                                },
                                "quantity": {
                                    "type": "string",
                                    "description": "The number of shares"
                                }
                            },
                            "required": ["name", "quantity"],
                            "additionalProperties": False
                        }
            }
        },
        "required": ["reason", "instance"],
        "additionalProperties": False
    }
    
    # DeLLMa ranking schema (for state-action pair ranking)
    dellma_ranking_schema = {
        "type": "object",
        "properties": {
            "decision": {
                "type": "string",
                "description": "The state-action pair you recommend, e.g. 'state-action pair 5'"
            },
            "rank": {
                "type": "array",
                "items": {
                    "type": "integer"
                },
                "description": "A list of integers that ranks the state-action pairs in decreasing rank of preference"
            },
            "explanation": {
                "type": "string",
                "description": "A detailed explanation of the reasoning behind your decision"
            }
        },
        "required": ["decision", "rank", "explanation"],
        "additionalProperties": False
    }
    
    # State forecasting schema (flexible - allows any state variable keys)
    state_forecasting_schema = {
        "type": "object",
        "additionalProperties": {
            "type": "object",
            "additionalProperties": {
                "type": "string"
            }
        }
    }
    
    if schema_type == "generation":
        return action_generation_schema
    elif schema_type == "selection":
        return action_selection_schema
    elif schema_type == "dellma-ranking" or schema_type == "ranking":
        return dellma_ranking_schema
    elif schema_type == "state-forecasting" or schema_type == "forecasting":
        return state_forecasting_schema
    else:
        # Default to generation schema
        return action_selection_schema2

async def json_inference_generation(
    system_prompt: str,
    user_prompt: str,
    model: str,
    temperature: float = 0.0,
    schema_type: str = "auto",
    n: int = 0
):
    client = get_client(model)
    
    # Detect schema type from prompt if auto
    if schema_type == "auto":
        if "sampled actions" in user_prompt.lower() or "action I should take" in user_prompt.lower():
            schema_type = "selection"
        else:
            schema_type = "generation"
    
    json_schema = get_json_schema(schema_type, n)
    cnt = 0
    total_cost = 0.0

    while True:
        # API 호출 시도
        api_success = False
        response = None
        response_text = ""
        
        cnt += 1
        if cnt > 3:
            tmp = {"result": []}
            tmp["result"] = [{"index": i, "instance": []} for i in range(1, n+1)]
            return tmp, total_cost
        
        while not api_success:
            try:
                # Use json_schema for supported models, json_object for others
                if supports_json_schema(model):
                    # Models that support json_schema
                    params = {
                        "model": model,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": schema_type,
                                "strict": True,
                                "schema": json_schema
                            }
                        },
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": temperature,
                    }
                else:
                    # Models that don't support json_schema - use json_object
                    params = {
                        "model": model,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt + "<json>"},
                        ]
                    }
                    if model not in ["gpt-5", "gpt-5-mini", "gpt-5-nano", "o4-mini", "o3"]:
                        params["temperature"] = temperature
                
                response = await client.chat.completions.create(**params)
                api_success = True
            except Exception as e:
                print(f"Error in json_inference API call: {e}")
                # Fallback to json_object if json_schema fails
                if "json_schema" in str(e) or "response_format" in str(e):
                    try:
                        params = {
                            "model": model,
                            "response_format": {"type": "json_object"},
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt + "<json>"},
                            ],
                            "temperature": temperature,
                        }
                        if model in ["gpt-5", "gpt-5-mini", "gpt-5-nano", "o4-mini"]:
                            params.pop("temperature", None)
                        response = await client.chat.completions.create(**params)
                        api_success = True
                    except Exception as e2:
                        print(f"Fallback also failed: {e2}")
                        response = None
                        # fallback도 실패하면 루프를 빠져나옴 (무한 루프 방지)
                        break
                else:
                    # json_schema 에러가 아닌 경우도 루프를 빠져나옴
                    break

        # response가 None이면 재시도
        if response is None or not hasattr(response, 'usage') or response.usage is None:
            print(f"Response is None or invalid, retrying...")
            continue

        # 응답 파싱
        try:
            input_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens
            total_cost += calculate_cost(input_tokens, output_tokens, model)
            response_text = response.choices[0].message.content
            response_text = response_text.replace("python", "").replace("json", "").replace("```", "")
        except Exception as e:
            print(f"Error parsing response: {e}")
            continue  # 재시도

        # JSON 파싱 시도
        response_json = None
        
        # If response_text is an escaped JSON string, unescape it first
        if isinstance(response_text, str):
            try:
                response_json = json.loads(response_text)
            except json.JSONDecodeError:
                try:
                    # Fallback to lowercase parsing
                    response_json = json.loads(response_text.lower())
                except json.JSONDecodeError:
                    # Try to extract JSON from markdown code blocks
                    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
                    if json_match:
                        json_text = json_match.group(1)
                    else:
                        # Try to find the first complete JSON object (from first { to matching })
                        brace_count = 0
                        start_idx = response_text.find('{')
                        if start_idx != -1:
                            end_idx = start_idx
                            for i in range(start_idx, len(response_text)):
                                if response_text[i] == '{':
                                    brace_count += 1
                                elif response_text[i] == '}':
                                    brace_count -= 1
                                    if brace_count == 0:
                                        end_idx = i
                                        break
                            if brace_count == 0:
                                json_text = response_text[start_idx:end_idx + 1]
                            else:
                                json_text = None
                        else:
                            json_text = None
                    
                    if json_text:
                        # Clean up common JSON issues
                        json_text = re.sub(r',\s*}', '}', json_text)
                        json_text = re.sub(r',\s*]', ']', json_text)
                        json_text = re.sub(r'\n\*\*.*$', '', json_text, flags=re.DOTALL)
                        json_text = re.sub(r'\n\n\*\*.*$', '', json_text, flags=re.DOTALL)
                        last_brace = json_text.rfind('}')
                        if last_brace != -1:
                            json_text = json_text[:last_brace + 1]
                        
                        try:
                            response_json = json.loads(json_text)
                        except json.JSONDecodeError:
                            # Try to fix common issues: missing quotes around unquoted keys
                            fixed_text = re.sub(r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', json_text)
                            try:
                                response_json = json.loads(fixed_text)
                            except json.JSONDecodeError:
                                # Try with lowercase
                                try:
                                    response_json = json.loads(json_text.lower())
                                except json.JSONDecodeError:
                                    response_json = None
        else:
            response_json = response_text

        # JSON 파싱 실패 시 재시도
        if response_json is None or not isinstance(response_json, dict):
            print(f"Failed to parse JSON, retrying...")
            continue

        # Validate response structure
        is_valid = False
        if schema_type == "generation":
            if "result" in response_json and isinstance(response_json["result"], list):
                if len(response_json["result"]) == n:
                    is_valid = True
        elif schema_type == "selection":
            if "instance" in response_json:
                is_valid = True
        elif schema_type == "dellma-ranking" or schema_type == "ranking":
            if "decision" in response_json and "rank" in response_json and "explanation" in response_json:
                if isinstance(response_json["rank"], list):
                    is_valid = True
        elif schema_type == "auto":
            # auto 모드: 상태 신념 분포인지 확인 (상태 변수 키들이 있는지)
            # 예: "economic health", "market sentiment" 등이 키로 있는 경우
            if isinstance(response_json, dict) and len(response_json) > 0:
                # 상태 변수 키 패턴 확인 (원본 DeLLMa 형식: "company growth of advanced micro devices (amd)" 등)
                state_patterns = ["economic health", "market sentiment", "growth prospects", "company growth", 
                                "financial health", "portfolio performance", "regulatory changes", 
                                "merges and major acquisitions", "company product launches"]
                has_state_keys = any(pattern in key.lower() for key in response_json.keys() for pattern in state_patterns)
                # 상태 변수 값이 딕셔너리이고 신념 값들을 포함하는지 확인
                if has_state_keys:
                    # 첫 번째 값이 딕셔너리이고 신념 값들(very likely, likely 등)을 포함하는지 확인
                    first_value = list(response_json.values())[0]
                    if isinstance(first_value, dict):
                        belief_words = ["likely", "unlikely"]
                        has_belief_values = any(any(bw in str(v).lower() for bw in belief_words) for v in first_value.values())
                        if has_belief_values:
                            is_valid = True
                # 일반적인 generation 또는 selection 형식도 허용
                if not is_valid and ("result" in response_json or "instance" in response_json):
                    is_valid = True

        # 검증 성공 시 반환
        if is_valid:
            return response_json, total_cost
        
        # 검증 실패 시 재시도
        print(f"Response validation failed, retrying...")
        print(f"  Schema type: {schema_type}")
        if schema_type == "dellma-ranking" or schema_type == "ranking":
            print(f"  Missing fields: decision={response_json.get('decision') is None}, rank={response_json.get('rank') is None}, explanation={response_json.get('explanation') is None}")
            if "rank" in response_json:
                print(f"  Rank type: {type(response_json['rank'])}, value: {response_json['rank']}")
        print(f"  Response keys: {list(response_json.keys()) if isinstance(response_json, dict) else 'not a dict'}")
        continue

async def json_inference(
    system_prompt: str,
    user_prompt: str,
    model: str,
    temperature: float = 0.0,
    schema_type: str = "auto"
):
    client = get_client(model)
    
    # Detect schema type from prompt if auto
    if schema_type == "auto":
        # State forecasting 감지 (belief distribution 관련 키워드)
        if any(keyword in user_prompt.lower() for keyword in [
            "belief distribution", "state variables", "state is a vector",
            "top 3 most likely values", "very likely", "likely", "unlikely"
        ]) and "state variable" in user_prompt.lower():
            schema_type = "state-forecasting"
        elif "sampled actions" in user_prompt.lower() or "action I should take" in user_prompt.lower():
            schema_type = "selection"
        else:
            schema_type = "generation"
    
    json_schema = get_json_schema(schema_type, 1)
    total_cost = 0.0

    while True:
        # API 호출 시도
        api_success = False
        response = None
        response_text = ""
        
        while not api_success:
            try:
                # Use json_schema for supported models, json_object for others
                if supports_json_schema(model):
                    # Models that support json_schema
                    params = {
                        "model": model,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": schema_type,
                                "strict": True,
                                "schema": json_schema
                            }
                        },
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": temperature,
                    }
                else:
                    # Models that don't support json_schema - use json_object
                    params = {
                        "model": model,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt + "<json>"},
                        ]
                    }
                    if model not in ["gpt-5", "gpt-5-mini", "gpt-5-nano", "o4-mini", "o3"]:
                        params["temperature"] = temperature
                
                response = await client.chat.completions.create(**params)
                api_success = True
            except Exception as e:
                print(f"Error in json_inference API call: {e}")
                # Fallback to json_object if json_schema fails
                if "json_schema" in str(e) or "response_format" in str(e):
                    try:
                        params = {
                            "model": model,
                            "response_format": {"type": "json_object"},
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt + "<json>"},
                            ],
                            "temperature": temperature,
                        }
                        if model in ["gpt-5", "gpt-5-mini", "gpt-5-nano", "o4-mini"]:
                            params.pop("temperature", None)
                        response = await client.chat.completions.create(**params)
                        api_success = True
                    except Exception as e2:
                        print(f"Fallback also failed: {e2}")
                        response = None
                        # fallback도 실패하면 루프를 빠져나옴 (무한 루프 방지)
                        break
                else:
                    # json_schema 에러가 아닌 경우도 루프를 빠져나옴
                    break

        # response가 None이면 재시도
        if response is None or not hasattr(response, 'usage') or response.usage is None:
            print(f"Response is None or invalid, retrying...")
            continue

        # 응답 파싱
        try:
            input_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens
            total_cost += calculate_cost(input_tokens, output_tokens, model)
            response_text = response.choices[0].message.content
            response_text = response_text.replace("python", "").replace("json", "").replace("```", "")
        except Exception as e:
            print(f"Error parsing response: {e}")
            continue  # 재시도

        # JSON 파싱 시도
        response_json = None
        
        # If response_text is an escaped JSON string, unescape it first
        if isinstance(response_text, str):
            try:
                response_json = json.loads(response_text)
            except json.JSONDecodeError:
                try:
                    # Fallback to lowercase parsing
                    response_json = json.loads(response_text.lower())
                except json.JSONDecodeError:
                    # Try to extract JSON from markdown code blocks
                    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
                    if json_match:
                        json_text = json_match.group(1)
                    else:
                        # Try to find the first complete JSON object (from first { to matching })
                        brace_count = 0
                        start_idx = response_text.find('{')
                        if start_idx != -1:
                            end_idx = start_idx
                            for i in range(start_idx, len(response_text)):
                                if response_text[i] == '{':
                                    brace_count += 1
                                elif response_text[i] == '}':
                                    brace_count -= 1
                                    if brace_count == 0:
                                        end_idx = i
                                        break
                            if brace_count == 0:
                                json_text = response_text[start_idx:end_idx + 1]
                            else:
                                json_text = None
                        else:
                            json_text = None
                    
                    if json_text:
                        # Clean up common JSON issues
                        json_text = re.sub(r',\s*}', '}', json_text)
                        json_text = re.sub(r',\s*]', ']', json_text)
                        json_text = re.sub(r'\n\*\*.*$', '', json_text, flags=re.DOTALL)
                        json_text = re.sub(r'\n\n\*\*.*$', '', json_text, flags=re.DOTALL)
                        last_brace = json_text.rfind('}')
                        if last_brace != -1:
                            json_text = json_text[:last_brace + 1]
                        
                        try:
                            response_json = json.loads(json_text)
                        except json.JSONDecodeError:
                            # Try to fix common issues: missing quotes around unquoted keys
                            fixed_text = re.sub(r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', json_text)
                            try:
                                response_json = json.loads(fixed_text)
                            except json.JSONDecodeError:
                                # Try with lowercase
                                try:
                                    response_json = json.loads(json_text.lower())
                                except json.JSONDecodeError:
                                    response_json = None
        else:
            response_json = response_text

        # JSON 파싱 실패 시 재시도
        if response_json is None or not isinstance(response_json, dict):
            print(f"Failed to parse JSON, retrying...")
            continue

        # Validate response structure
        is_valid = False
        if schema_type == "generation":
            if "result" in response_json and isinstance(response_json["result"], list):
                if len(response_json["result"]) == 15:
                    is_valid = True
        elif schema_type == "selection":
            if "instance" in response_json:
                is_valid = True
        elif schema_type == "dellma-ranking" or schema_type == "ranking":
            if "decision" in response_json and "rank" in response_json and "explanation" in response_json:
                if isinstance(response_json["rank"], list):
                    is_valid = True
        elif schema_type == "state-forecasting" or schema_type == "forecasting":
            # State forecasting: state 변수 키들이 있고, 각 값이 딕셔너리이며 belief 값들을 포함
            if isinstance(response_json, dict) and len(response_json) > 0:
                # 상태 변수 키 패턴 확인
                state_patterns = ["economic health", "market sentiment", "company growth", 
                                "financial health", "regulatory changes", 
                                "merges and major acquisitions", "company product launches"]
                has_state_keys = any(
                    any(pattern in key.lower() for pattern in state_patterns) 
                    for key in response_json.keys()
                )
                if has_state_keys:
                    # 첫 번째 값이 딕셔너리인지 확인
                    first_value = list(response_json.values())[0]
                    if isinstance(first_value, dict):
                        # belief 값들이 문자열인지 확인 (very likely, likely 등)
                        belief_words = ["likely", "unlikely"]
                        has_belief_values = any(
                            isinstance(v, str) and any(bw in v.lower() for bw in belief_words)
                            for v in first_value.values()
                        )
                        if has_belief_values:
                            is_valid = True
                    # 또는 충분한 수의 state 변수가 있으면 유효하다고 간주
                    elif len(response_json) >= 5:
                        is_valid = True
                # 충분한 수의 키가 있고 모두 딕셔너리 값이면 유효하다고 간주
                elif len(response_json) >= 5 and all(isinstance(v, dict) for v in response_json.values()):
                    is_valid = True
        elif schema_type == "auto":
            # auto 모드: 상태 신념 분포인지 확인 (상태 변수 키들이 있는지)
            # 예: "economic health", "market sentiment" 등이 키로 있는 경우
            if isinstance(response_json, dict) and len(response_json) > 0:
                # 상태 변수 키 패턴 확인 (원본 DeLLMa 형식: "company growth of advanced micro devices (amd)" 등)
                state_patterns = ["economic health", "market sentiment", "growth prospects", "company growth", 
                                "financial health", "portfolio performance", "regulatory changes", 
                                "merges and major acquisitions", "company product launches"]
                has_state_keys = any(pattern in key.lower() for key in response_json.keys() for pattern in state_patterns)
                # 상태 변수 값이 딕셔너리이고 신념 값들을 포함하는지 확인
                if has_state_keys:
                    # 첫 번째 값이 딕셔너리이고 신념 값들(very likely, likely 등)을 포함하는지 확인
                    first_value = list(response_json.values())[0]
                    if isinstance(first_value, dict):
                        belief_words = ["likely", "unlikely"]
                        has_belief_values = any(any(bw in str(v).lower() for bw in belief_words) for v in first_value.values())
                        if has_belief_values:
                            is_valid = True
                # 일반적인 generation 또는 selection 형식도 허용
                if not is_valid and ("result" in response_json or "instance" in response_json):
                    is_valid = True

        # 검증 성공 시 반환
        if is_valid:
            return response_json, total_cost
        
        # 검증 실패 시 재시도
        print(f"Response validation failed, retrying...")
        print(f"  Schema type: {schema_type}")
        if schema_type == "dellma-ranking" or schema_type == "ranking":
            print(f"  Missing fields: decision={response_json.get('decision') is None}, rank={response_json.get('rank') is None}, explanation={response_json.get('explanation') is None}")
            if "rank" in response_json:
                print(f"  Rank type: {type(response_json['rank'])}, value: {response_json['rank']}")
        print(f"  Response keys: {list(response_json.keys()) if isinstance(response_json, dict) else 'not a dict'}")
        continue

async def json_inferences(
    system_prompt: str,
    user_prompt: str,
    model: str,
    temperature: float = 0.0,
    n: int = 20
):
    client = get_client(model)
    success = False

    while not success:
        try:
            response = await client.chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt + "<json>"},
                ],
                temperature=temperature,
                n=n
            )
            success = True
        except Exception as e:
            print(e)

    try:
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        total_cost = calculate_cost(input_tokens, output_tokens, model)
        output = []
        for i in range(n):
            output.append(response.choices[i].message.content)
    except Exception as e:
        print(e)
        output = ""

    try:
        for i in range(n):
            output[i] = json.loads(output[i].lower())
            output[i]["index"] = i
    except:
        output = output

    return output, total_cost
