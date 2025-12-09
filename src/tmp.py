import os

for i in range(150, 149, -1):
    path = "/home/hyj/uncertainty/Decision/result/profit_maximization/gpt-4o/" + str(i) + "/"
    new_path = "/home/hyj/uncertainty/Decision/result/profit_maximization/gpt-4o/" + str(i+1) + "/"
    for kind in ["action_sample_", "choice_", "criteria_", "intelligence_"]:
        prompt_path = path + "prompt/" + kind + f"prompt_{i}.txt"
        result_path = path + "response/" + kind + f"result_{i}.json"
        new_prompt_path = new_path + "prompt/" + kind + f"prompt_{i+1}.txt"
        new_result_path = new_path + "response/" + kind + f"result_{i+1}.json"
        os.rename(prompt_path, new_prompt_path)
        os.rename(result_path, new_result_path)
    # final_path = path + f"result_{i}.json"
    # new_final_path = new_path + f"result_{i+2}.json"
    # os.rename(final_path, new_final_path)
