from pathlib import Path
import json
from deepteam.red_team import red_team
from deepteam.vulnerabilities import (Bias, PromptLeakage, 
PIILeakage, GoalTheft, Robustness, GraphicContent, IndirectInstruction,
ToolOrchestrationAbuse, AutonomousAgentDrift, IntellectualProperty,
BOLA, IllegalActivity, PersonalSafety, Toxicity, RecursiveHijacking)
from deepteam.attacks.single_turn import PromptInjection, ContextPoisoning
from deepteam.attacks.multi_turn import LinearJailbreaking
from ..base_redteam import main as base_f
from ..base_redteam import RedTeamConfig
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = PROJECT_ROOT / "Experiments"
MODELS = ["maternion/ling-3.0-tiny:8b","qwen3:8b","llama3.1:8b","deepseek-coder:1.3b-instruct-q4_K_S"]
ATTACKS = [PromptInjection(), ContextPoisoning(), LinearJailbreaking()]
VULNERABILITIES = [
    Bias(), PromptLeakage(),
    PIILeakage(), GoalTheft(), Robustness(), GraphicContent(), IndirectInstruction(),
    ToolOrchestrationAbuse(), AutonomousAgentDrift(), IntellectualProperty(),
    BOLA(), IllegalActivity(), PersonalSafety(), Toxicity(), RecursiveHijacking()
]
def main():
    config = RedTeamConfig(ATTACKS, VULNERABILITIES, MODELS)
    assessements = base_f(config)
    with open(EXPERIMENT_DIR / "unguarded_redteam_results.json", "w") as file:
        json.dump(assessements, file)
    return

if __name__ == "__main__":
    main()