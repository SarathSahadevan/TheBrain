# energy budget per cognition cycle
TOTAL_ENERGY = 100

# max iterations per task
MAX_CYCLES = 5

# confidence threshold to stop
CONFIDENCE_THRESHOLD = 0.85

# run module calls concurrently in each cycle
PARALLEL_EXECUTION = True

# max modules allowed to spend energy in one cycle
MODULES_PER_CYCLE = 4

# probability of replacing one top-fit module with a random challenger
EVOLUTION_MUTATION_RATE = 0.25

# number of top hypotheses included in negotiation
NEGOTIATION_TOP_K = 3

# only rewrite the goal when confidence reaches this floor
GOAL_REWRITE_MIN_CONFIDENCE = 0.55

# novelty checks use the latest N memory entries
CURIOSITY_MEMORY_WINDOW = 20

# simple reinforcement weights
REWARD_WEIGHTS = {
    "confidence": 0.55,
    "curiosity": 0.30,
    "winner_bonus": 0.25,
}

# preferred runtime target (Apple Silicon friendly)
DEVICE_PREFERENCE = "apple_silicon_mps"

# model names per module (each must use a distinct architecture)
MODELS = {
    "planner": "planner_transformer",
    "reasoner": "reasoner_gru",
    "critic": "critic_cnn",
    "simulator": "simulator_moe",
    "reflector": "reflector_hopfield",
}

# architecture + behavioral profile for each cognitive module
MODEL_PROFILES = {
    "planner_transformer": {
        "role": "planner",
        "cognitive_role": [
            "decompose_goals",
            "generate_multi_step_plans",
            "propose_alternatives",
            "maintain_high_abstraction",
        ],
        "architecture": "hierarchical_instruction_transformer",
        "required_characteristics": [
            "strong_instruction_following",
            "task_decomposition",
            "medium_reasoning_depth",
            "moderate_creativity",
            "controlled_verbosity",
        ],
        "temperature_range": (0.6, 0.8),
        "default_temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.05,
        "structured_output": "json",
        "training_objectives": [
            "planning_tasks",
            "workflow_breakdowns",
            "multi_step_reasoning_traces",
            "light_rl_task_completion",
        ],
        "size_profile": "medium",
    },
    "reasoner_gru": {
        "role": "reasoner",
        "cognitive_role": [
            "deep_chain_of_thought",
            "logical_deduction",
            "causal_inference",
            "constraint_satisfaction",
        ],
        "architecture": "deep_deliberation_recurrent_decoder",
        "required_characteristics": [
            "deterministic",
            "stable_reasoning_paths",
            "low_hallucination_tolerance",
            "long_reasoning_chain_support",
        ],
        "temperature_range": (0.3, 0.5),
        "default_temperature": 0.4,
        "top_p": 0.85,
        "repetition_penalty": 1.20,
        "structured_output": "reasoning_trace",
        "training_objectives": [
            "logical_reasoning",
            "formal_proofs",
            "stepwise_math",
            "structured_debate",
        ],
        "size_profile": "medium_plus",
    },
    "critic_cnn": {
        "role": "critic",
        "cognitive_role": [
            "weakness_attack",
            "hallucination_detection",
            "fallacy_detection",
            "assumption_gap_flagging",
            "risk_scoring",
        ],
        "architecture": "evidence_focused_text_cnn",
        "required_characteristics": [
            "conservative",
            "adversarial",
            "precision_oriented",
            "minimal_creativity",
        ],
        "temperature_range": (0.2, 0.4),
        "default_temperature": 0.3,
        "top_p": 0.8,
        "repetition_penalty": 1.25,
        "structured_output": "json",
        "training_objectives": [
            "fact_checking",
            "error_detection",
            "red_teaming",
            "logical_inconsistency_detection",
        ],
        "size_profile": "small_to_medium",
    },
    "simulator_moe": {
        "role": "simulator",
        "cognitive_role": [
            "counterfactual_reasoning",
            "consequence_prediction",
            "hypothetical_scenario_generation",
            "branching_future_exploration",
        ],
        "architecture": "counterfactual_moe_decoder",
        "required_characteristics": [
            "creative_but_bounded",
            "multi_outcome_generation",
            "uncertainty_handling",
            "narrative_simulation",
        ],
        "temperature_range": (0.6, 0.9),
        "default_temperature": 0.75,
        "top_p": 0.92,
        "repetition_penalty": 1.03,
        "structured_output": "json",
        "training_objectives": [
            "scenario_modeling",
            "strategic_simulation",
            "decision_consequence_modeling",
        ],
        "size_profile": "medium",
    },
    "reflector_hopfield": {
        "role": "reflector",
        "cognitive_role": [
            "performance_evaluation",
            "expected_vs_actual_analysis",
            "strategy_rule_updates",
            "meta_memory_summarization",
        ],
        "architecture": "meta_cognition_memory_augmented_decoder",
        "required_characteristics": [
            "balanced_reasoning",
            "pattern_extraction",
            "self_evaluation",
            "experience_generalization",
        ],
        "temperature_range": (0.4, 0.6),
        "default_temperature": 0.5,
        "top_p": 0.88,
        "repetition_penalty": 1.10,
        "structured_output": "json",
        "training_objectives": [
            "self_improvement",
            "error_analysis",
            "strategy_optimization",
            "retrospective_reasoning",
        ],
        "size_profile": "small_to_medium",
    },
}

# concrete small-model dimensions for each decoder architecture
SLM_MODEL_CONFIGS = {
    "planner_transformer": {
        "d_model": 40,
        "n_heads": 2,
        "n_layers": 2,
        "ff_mult": 2,
        "context": 48,
        "seed": 11,
    },
    "reasoner_gru": {
        "d_model": 48,
        "n_heads": 2,
        "n_layers": 3,
        "ff_mult": 2,
        "context": 48,
        "seed": 23,
    },
    "critic_cnn": {
        "d_model": 32,
        "n_heads": 2,
        "n_layers": 2,
        "ff_mult": 2,
        "context": 48,
        "conv_kernel": 5,
        "seed": 31,
    },
    "simulator_moe": {
        "d_model": 40,
        "n_heads": 2,
        "n_layers": 2,
        "ff_mult": 2,
        "n_experts": 3,
        "context": 48,
        "seed": 47,
    },
    "reflector_hopfield": {
        "d_model": 32,
        "n_heads": 2,
        "n_layers": 2,
        "ff_mult": 2,
        "memory_slots": 10,
        "context": 48,
        "seed": 59,
    },
}
