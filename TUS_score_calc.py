from typing import List, Dict, Any
import numpy as np

class TaskUnderstandingScore:
    """
    Calculate Task Understanding Score (TUS@m) as defined in the DFIR-Metric paper.
    
    TUS measures the average proportion of criteria satisfied across all evaluated responses,
    rewarding partial progress even when no complete solution is achieved.
    """
    
    def __init__(self, criteria_names: List[str]):
        """
        Initialize with the list of criteria for the task.
        
        Parameters:
        -----------
        criteria_names : List[str]
            Names/descriptions of the m criteria (e.g., ['offset', 'path', 'search_string', 'extension'])
        """
        self.criteria_names = criteria_names
        self.m = len(criteria_names)
    
    def score_response(self, satisfied_criteria: List[bool]) -> float:
        """
        Score a single response based on which criteria were satisfied.
        
        Parameters:
        -----------
        satisfied_criteria : List[bool]
            List of m booleans indicating whether each criterion was satisfied
        
        Returns:
        --------
        float
            Proportion of criteria satisfied for this response (0.0 to 1.0)
        """
        if len(satisfied_criteria) != self.m:
            raise ValueError(f"Expected {self.m} criteria, got {len(satisfied_criteria)}")
        return sum(satisfied_criteria) / self.m
    
    def calculate_tus(self, all_responses: List[List[bool]]) -> float:
        """
        Calculate TUS@m across all responses.
        
        Parameters:
        -----------
        all_responses : List[List[bool]]
            List where each element is a list of m booleans for a response
        
        Returns:
        --------
        float
            Task Understanding Score (0.0 to 1.0)
        """
        if not all_responses:
            return 0.0
        
        total_score = 0.0
        for response in all_responses:
            total_score += self.score_response(response)
        
        return total_score / len(all_responses)
    
    def detailed_report(self, all_responses: List[List[bool]]) -> Dict[str, Any]:
        """
        Generate a detailed report including per-criteria satisfaction rates.
        
        Parameters:
        -----------
        all_responses : List[List[bool]]
            List of responses, each with m boolean criteria
        
        Returns:
        --------
        Dict
            Detailed statistics including TUS and per-criteria performance
        """
        n_questions = len(all_responses)
        if n_questions == 0:
            return {'TUS': 0.0, 'n_questions': 0, 'per_criteria': {}}
        
        # Calculate TUS
        tus = self.calculate_tus(all_responses)
        
        # Calculate per-criteria satisfaction rates
        per_criteria = {}
        for j, criterion_name in enumerate(self.criteria_names):
            satisfied_count = sum(1 for response in all_responses if response[j])
            per_criteria[criterion_name] = {
                'satisfied': satisfied_count,
                'total': n_questions,
                'rate': satisfied_count / n_questions if n_questions > 0 else 0.0
            }
        
        # Distribution of scores (how many questions got 0/m, 1/m, ..., m/m criteria)
        score_distribution = {}
        for response in all_responses:
            score = sum(response)
            score_distribution[score] = score_distribution.get(score, 0) + 1
        
        return {
            'TUS': tus,
            'm': self.m,
            'n_questions': n_questions,
            'per_criteria': per_criteria,
            'score_distribution': score_distribution,
            'mean_criteria_satisfied': sum(sum(r) for r in all_responses) / n_questions
        }


# ============= EXAMPLE 1: NIST String Search (m=4) =============

print("=" * 60)
print("EXAMPLE 1: NIST String Search Task (m=4 criteria)")
print("=" * 60)

# Define the 4 criteria from the paper
criteria_nist = [
    "offset",           # c1: Determine right file system offset
    "image_path",       # c2: Identify image path in directory
    "search_target",    # c3: Identify correct search string/regex target
    "file_extension"    # c4: Identify right extension (.docx, .txt, etc.)
]

tus_evaluator = TaskUnderstandingScore(criteria_nist)

# Simulate 5 responses (like the paper's 500, but smaller for demo)
# Each response is [c1, c2, c3, c4] as booleans
responses_nist = [
    [True, True, True, True],    # Perfect: all 4 criteria
    [True, True, False, False],  # Partial: 2 criteria
    [True, False, True, False],  # Partial: 2 criteria
    [True, True, False, True],   # Partial: 3 criteria
    [False, False, False, False] # No criteria
]

print("\nResponses (c1=offset, c2=path, c3=search, c4=extension):")
for i, resp in enumerate(responses_nist):
    score = tus_evaluator.score_response(resp)
    print(f"  Q{i+1}: {resp} -> Score: {score:.2f} ({sum(resp)}/{tus_evaluator.m})")

report = tus_evaluator.detailed_report(responses_nist)
print(f"\n--- Results ---")
print(f"TUS@4 = {report['TUS']:.2%}")
print(f"Mean criteria satisfied per question: {report['mean_criteria_satisfied']:.2f}/{report['m']}")


# ============= EXAMPLE 2: Comparing Models with Zero Accuracy =============

print("\n" + "=" * 60)
print("EXAMPLE 2: Comparing Models When Accuracy = 0%")
print("=" * 60)

# Imagine 100 questions, both models got ZERO fully correct
# But TUS reveals which is closer to the solution

np.random.seed(42)
n_questions = 100
m = 4

# Model A: Random chance (25% chance per criterion)
model_a_responses = [
    [bool(np.random.random() < 0.25) for _ in range(m)] 
    for _ in range(n_questions)
]

# Model B: Better but still no perfect answers
# Gets c1 and c2 right 80% of the time, but struggles with c3 and c4
model_b_responses = []
for _ in range(n_questions):
    resp = [
        np.random.random() < 0.80,  # c1: good
        np.random.random() < 0.80,  # c2: good
        np.random.random() < 0.20,  # c3: poor
        np.random.random() < 0.10   # c4: very poor
    ]
    model_b_responses.append(resp)

# Calculate accuracy (perfect = all 4 criteria)
def calculate_accuracy(responses, m):
    perfect_count = sum(1 for r in responses if sum(r) == m)
    return perfect_count / len(responses)

print(f"\nModel A - Perfect solutions: {calculate_accuracy(model_a_responses, m)*100:.1f}%")
print(f"Model B - Perfect solutions: {calculate_accuracy(model_b_responses, m)*100:.1f}%")
print("Both have 0% accuracy!\n")

# But TUS tells a different story:
tus_a = tus_evaluator.calculate_tus(model_a_responses)
tus_b = tus_evaluator.calculate_tus(model_b_responses)

print(f"Model A - TUS@4: {tus_a:.2%}")
print(f"Model B - TUS@4: {tus_b:.2%}")
print(f"\n→ Model B is {tus_b/tus_a:.1f}x better according to TUS,")
print("  even though both have 0% accuracy!")


# ============= EXAMPLE 3: Replicating Paper Results =============

print("\n" + "=" * 60)
print("EXAMPLE 3: Replicating Paper's Table 4 (NIST String Search)")
print("=" * 60)

# Based on Table 4 from the paper:
# GPT-4.1 has TUS@4 = 38.52%
# GPT-4o has TUS@4 = 27.99%
# Gemini 2.5 Flash has TUS@4 = 25.88%

# Let's simulate what these scores mean:
# For 500 questions (from paper: |Q| = 500)

paper_results = {
    "GPT-4.1": 0.3852,
    "GPT-4o": 0.2799,
    "Gemini 2.5 Flash": 0.2588,
    "Claude 3.7 Sonnet": 0.2475,
    "DeepSeek V3": 0.2240,
}

print("\nModel Performance on NIST String Search (500 tasks):")
print(f"{'Model':<20} {'TUS@4':<10} {'Interpretation'}")
print("-" * 55)

for model, tus in paper_results.items():
    # Interpret: out of 4 criteria per task, how many on average?
    avg_criteria = tus * 4
    interpretation = f"{avg_criteria:.1f}/4 criteria on avg"
    print(f"{model:<20} {tus:.2%}      {interpretation}")

print("\nKey insight: Even the best model (GPT-4.1) only achieves")
print("38.5% of possible points - no model fully solved any task,")
print("but GPT-4.1 was closest to correct solutions.")


# ============= EXAMPLE 4: Custom Criteria for a CTF Task =============

print("\n" + "=" * 60)
print("EXAMPLE 4: CTF Task with Custom Criteria")
print("=" * 60)

# Example: A CTF task asking to "Find the flag in this hex dump"
# We define 3 criteria (m=3):
# c1: Correctly identifies XOR key (0x55 in the example)
# c2: Successfully decodes hex string
# c3: Returns flag in correct format

ctf_criteria = [
    "xor_key_identified",   # c1: Found XOR key 0x55
    "hex_decoded",          # c2: Decoded hex to readable text
    "flag_format_correct"   # c3: Output like "FLAG{...}"
]

ctf_evaluator = TaskUnderstandingScore(ctf_criteria)

# Simulate 10 model responses
ctf_responses = [
    [True, True, True],   # Perfect: finds key, decodes, correct format
    [True, True, False],  # Good: finds key and decodes, but wrong format
    [True, False, False], # Partial: only finds XOR key
    [False, False, False],# Nothing
    [True, True, True],   # Another perfect
    [True, False, False],
    [False, True, False], # Unlikely: decoded without key? (model guessed hex)
    [True, True, False],
    [False, False, False],
    [True, True, True],
]

ctf_report = ctf_evaluator.detailed_report(ctf_responses)

print(f"\nCTF Task Results ({len(ctf_responses)} attempts):")
print(f"TUS@3 = {ctf_report['TUS']:.2%}")
print(f"\nPer-criteria breakdown:")
for criterion, stats in ctf_report['per_criteria'].items():
    print(f"  {criterion}: {stats['satisfied']}/{stats['total']} ({stats['rate']:.0%})")

print(f"\nDistribution of criteria met per response:")
for score in sorted(ctf_report['score_distribution'].keys()):
    count = ctf_report['score_distribution'][score]
    print(f"  {score}/{ctf_evaluator.m} criteria: {count} responses ({count/len(ctf_responses):.0%})")
