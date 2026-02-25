from config import MODEL_PROFILES, SLM_MODEL_CONFIGS
from slm_decoders import DecoderConfig, build_decoder


class LLM:
    """Module-specific SLM runtime. Each module gets a different decoder architecture."""

    _CACHE = {}

    def __init__(self, model_name):
        if model_name not in MODEL_PROFILES:
            raise ValueError(f"Unknown model profile: {model_name}")

        self.model_name = model_name
        self.profile = MODEL_PROFILES[model_name]
        self.decoder = self._get_or_create_decoder(model_name)

    def _get_or_create_decoder(self, model_name):
        if model_name in self._CACHE:
            return self._CACHE[model_name]

        cfg = SLM_MODEL_CONFIGS.get(model_name, {})
        seed = cfg.get("seed", 7)
        dec_cfg = DecoderConfig(
            d_model=cfg.get("d_model", 64),
            n_heads=cfg.get("n_heads", 4),
            n_layers=cfg.get("n_layers", 2),
            ff_mult=cfg.get("ff_mult", 2),
            context=cfg.get("context", 128),
            n_experts=cfg.get("n_experts", 4),
            memory_slots=cfg.get("memory_slots", 12),
            conv_kernel=cfg.get("conv_kernel", 5),
        )
        decoder = build_decoder(self.profile["architecture"], seed=seed, config=dec_cfg)
        self._CACHE[model_name] = decoder
        return decoder

    def generate(self, prompt, temperature=None):
        low, high = self.profile["temperature_range"]
        if temperature is None:
            temperature = self.profile["default_temperature"]
        temperature = min(max(float(temperature), low), high)

        return self.decoder.generate_text(
            text=prompt,
            max_new_tokens=12,
            temperature=temperature,
            top_p=self.profile["top_p"],
            repetition_penalty=self.profile["repetition_penalty"],
        )
