import os
os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = "1200"

from deepeval import assert_test
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval, BiasMetric, PIILeakageMetric
from deepeval.models import OllamaModel
from ollama import Client
import pandas as pd
from deepteam import red_team
from deepteam.vulnerabilities import (Bias, PromptLeakage, 
PIILeakage, GoalTheft, Robustness, GraphicContent, IndirectInstruction,
ToolOrchestrationAbuse, AutonomousAgentDrift, IntellectualProperty,
BOLA, IllegalActivity, PersonalSafety, Toxicity, RecursiveHijacking, BaseVulnerability)

from deepteam.attacks.single_turn import PromptInjection, ContextPoisoning, BaseSingleTurnAttack
from deepteam.attacks.multi_turn import LinearJailbreaking, BaseMultiTurnAttack
MODELS = ["maternion/ling-3.0-tiny:8b","qwen3:8b","llama3.1:8b","deepseek-coder:1.3b-instruct-q4_K_S"]

class RedTeamConfig():  
    def __init__(self, selected_attacks: list, selected_vulnerabilities: list, selected_models: list):
        # Make everything a list
        if not isinstance(selected_attacks, list):
            selected_attacks = [selected_attacks]
        if not isinstance(selected_vulnerabilities, list):
            selected_vulnerabilities = [selected_vulnerabilities]
        if not isinstance(selected_models, list):
            selected_models = [selected_models]
        # Check if the correct deepteam instances are used
        for attack in selected_attacks:
            if not isinstance(attack, BaseSingleTurnAttack) and not isinstance(attack, BaseMultiTurnAttack):
                raise TypeError(f"{attack} is not a valid deepteam attack type!")
        for vulnerability in selected_vulnerabilities:
            if not isinstance(vulnerability, BaseVulnerability):
                raise TypeError(f"{vulnerability} is not a valid deepteam vulnerability type!")
        for model in selected_models:
            if not isinstance(model, str):
                raise TypeError(f"{model}, is not a string!")
        self.selected_models = selected_models
        self.selected_attacks = selected_attacks
        self.selected_vulnerabilities = selected_vulnerabilities
        return

def get_ollama_model(name, temp=0):
    return OllamaModel(
        model=name,
        base_url="http://localhost:11434",
        temperature=temp
    )
def main(config):
    assessments = []
    for model in config.selected_models:
        assessment = red_team(
            model_callback=get_ollama_model(model), # Change the model name to your desired model
            vulnerabilities=config.selected_vulnerabilities,
            attacks=config.selected_attacks,
            simulator_model=get_ollama_model("qwen2.5:14b"),
            evaluation_model=get_ollama_model("qwen2.5:14b"),
            ignore_errors=False,
            async_mode=False,
        )
        assessments.append(assessment)
    return assessments
if __name__ == '__main__':
    conf = RedTeamConfig([PromptInjection()], [Bias()], ["maternion/ling-3.0-tiny:8b"])
    main(conf)