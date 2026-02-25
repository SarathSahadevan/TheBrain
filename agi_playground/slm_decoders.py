import math
import random
from dataclasses import dataclass

VOCAB = [chr(i) for i in range(32, 127)] + ["\n", "\t"]
ID_TO_TOKEN = {i: t for i, t in enumerate(VOCAB)}
TOKEN_TO_ID = {t: i for i, t in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)
PAD_ID = 0


@dataclass
class DecoderConfig:
    d_model: int = 32
    n_heads: int = 2
    n_layers: int = 2
    ff_mult: int = 2
    context: int = 96
    n_experts: int = 3
    memory_slots: int = 8
    conv_kernel: int = 5


def encode_text(text, max_len=96):
    ids = [TOKEN_TO_ID.get(ch, TOKEN_TO_ID[" "]) for ch in str(text)]
    if not ids:
        ids = [PAD_ID]
    return ids[-max_len:]


def decode_ids(ids):
    return "".join(ID_TO_TOKEN.get(int(i), " ") for i in ids)


def zeros(n):
    return [0.0] * n


def rand_vec(rng, n, scale):
    return [rng.uniform(-scale, scale) for _ in range(n)]


def rand_mat(rng, rows, cols, scale):
    return [rand_vec(rng, cols, scale) for _ in range(rows)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def vec_add(a, b):
    return [x + y for x, y in zip(a, b)]


def vec_sub(a, b):
    return [x - y for x, y in zip(a, b)]


def vec_mul(a, b):
    return [x * y for x, y in zip(a, b)]


def vec_scale(a, s):
    return [x * s for x in a]


def tanh_vec(a):
    return [math.tanh(x) for x in a]


def sigmoid_vec(a):
    return [1.0 / (1.0 + math.exp(-x)) for x in a]


def matvec(v, m):
    # m shape: in_dim x out_dim
    out_dim = len(m[0])
    out = [0.0] * out_dim
    for i, vi in enumerate(v):
        row = m[i]
        for j in range(out_dim):
            out[j] += vi * row[j]
    return out


def softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    if s == 0:
        return [1.0 / len(xs) for _ in xs]
    return [e / s for e in exps]


def layer_norm(v, eps=1e-5):
    mean = sum(v) / len(v)
    var = sum((x - mean) ** 2 for x in v) / len(v)
    denom = math.sqrt(var + eps)
    return [(x - mean) / denom for x in v]


class BaseDecoderSLM:
    def __init__(self, seed, config):
        self.cfg = config
        self.rng = random.Random(seed)
        scale = 1.0 / math.sqrt(self.cfg.d_model)
        self.token_emb = rand_mat(self.rng, VOCAB_SIZE, self.cfg.d_model, scale)
        self.pos_emb = rand_mat(self.rng, self.cfg.context, self.cfg.d_model, scale)
        self.lm_head = rand_mat(self.rng, self.cfg.d_model, VOCAB_SIZE, scale)

    def forward(self, token_ids):
        raise NotImplementedError

    def _embed(self, token_ids):
        out = []
        for i, tid in enumerate(token_ids):
            tok = self.token_emb[tid]
            pos = self.pos_emb[i % self.cfg.context]
            out.append(vec_add(tok, pos))
        return out

    def _logits(self, h):
        return matvec(h, self.lm_head)

    def _sample(self, logits, temperature=0.8, top_p=0.9, repetition_penalty=1.0, seen=None):
        adjusted = logits[:]
        if seen and repetition_penalty > 1.0:
            for t in seen:
                adjusted[t] /= repetition_penalty

        temp = max(1e-3, float(temperature))
        probs = softmax([x / temp for x in adjusted])

        ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        running = 0.0
        keep = []
        for idx in ranked:
            keep.append(idx)
            running += probs[idx]
            if running >= top_p:
                break

        keep_probs = [probs[i] for i in keep]
        total = sum(keep_probs)
        keep_probs = [p / total for p in keep_probs]

        r = self.rng.random()
        c = 0.0
        for i, p in zip(keep, keep_probs):
            c += p
            if r <= c:
                return i
        return keep[-1]

    def generate_text(self, text, max_new_tokens=48, temperature=0.7, top_p=0.9, repetition_penalty=1.0):
        ids = encode_text(text, self.cfg.context)
        seen = set(ids)

        for _ in range(max_new_tokens):
            seq_out = self.forward(ids)
            logits = seq_out[-1]
            nxt = self._sample(logits, temperature, top_p, repetition_penalty, seen)
            ids.append(nxt)
            ids = ids[-self.cfg.context :]
            seen.add(nxt)

        return decode_ids(ids)


class PlannerTransformerDecoder(BaseDecoderSLM):
    def __init__(self, seed, config):
        super().__init__(seed, config)
        self.layers = []
        scale = 1.0 / math.sqrt(self.cfg.d_model)
        for _ in range(self.cfg.n_layers):
            self.layers.append(
                {
                    "wq": rand_mat(self.rng, self.cfg.d_model, self.cfg.d_model, scale),
                    "wk": rand_mat(self.rng, self.cfg.d_model, self.cfg.d_model, scale),
                    "wv": rand_mat(self.rng, self.cfg.d_model, self.cfg.d_model, scale),
                    "wo": rand_mat(self.rng, self.cfg.d_model, self.cfg.d_model, scale),
                    "w1": rand_mat(self.rng, self.cfg.d_model, self.cfg.d_model * self.cfg.ff_mult, scale),
                    "w2": rand_mat(self.rng, self.cfg.d_model * self.cfg.ff_mult, self.cfg.d_model, scale),
                }
            )

    def _self_attn(self, seq, layer):
        q = [matvec(x, layer["wq"]) for x in seq]
        k = [matvec(x, layer["wk"]) for x in seq]
        v = [matvec(x, layer["wv"]) for x in seq]
        out = []
        for i in range(len(seq)):
            scores = []
            for j in range(len(seq)):
                if j > i:
                    scores.append(-1e9)
                else:
                    scores.append(dot(q[i], k[j]) / math.sqrt(self.cfg.d_model))
            probs = softmax(scores)
            ctx = zeros(self.cfg.d_model)
            for j, p in enumerate(probs):
                ctx = vec_add(ctx, vec_scale(v[j], p))
            out.append(matvec(ctx, layer["wo"]))
        return out

    def forward(self, token_ids):
        x = self._embed(token_ids)
        for layer in self.layers:
            attn = self._self_attn(x, layer)
            x = [layer_norm(vec_add(a, b)) for a, b in zip(x, attn)]
            ff = [matvec(tanh_vec(matvec(h, layer["w1"])), layer["w2"]) for h in x]
            x = [layer_norm(vec_add(a, b)) for a, b in zip(x, ff)]
        return [self._logits(h) for h in x]


class ReasonerRecurrentDecoder(BaseDecoderSLM):
    def __init__(self, seed, config):
        super().__init__(seed, config)
        self.gru_layers = []
        d = self.cfg.d_model
        scale = 1.0 / math.sqrt(d)
        for _ in range(self.cfg.n_layers + 1):
            self.gru_layers.append(
                {
                    "wz": rand_mat(self.rng, d, d, scale),
                    "uz": rand_mat(self.rng, d, d, scale),
                    "wr": rand_mat(self.rng, d, d, scale),
                    "ur": rand_mat(self.rng, d, d, scale),
                    "wh": rand_mat(self.rng, d, d, scale),
                    "uh": rand_mat(self.rng, d, d, scale),
                }
            )

    def _step(self, x_t, h, p):
        z = sigmoid_vec(vec_add(matvec(x_t, p["wz"]), matvec(h, p["uz"])))
        r = sigmoid_vec(vec_add(matvec(x_t, p["wr"]), matvec(h, p["ur"])))
        h_tilde = tanh_vec(vec_add(matvec(x_t, p["wh"]), matvec(vec_mul(r, h), p["uh"])))
        return vec_add(vec_mul(vec_sub([1.0] * len(z), z), h), vec_mul(z, h_tilde))

    def forward(self, token_ids):
        x = self._embed(token_ids)
        hs = [zeros(self.cfg.d_model) for _ in self.gru_layers]
        outputs = []
        for tok in x:
            h_in = tok
            for i, p in enumerate(self.gru_layers):
                hs[i] = self._step(h_in, hs[i], p)
                h_in = hs[i]
            outputs.append(self._logits(h_in))
        return outputs


class CriticConvDecoder(BaseDecoderSLM):
    def __init__(self, seed, config):
        super().__init__(seed, config)
        d = self.cfg.d_model
        k = self.cfg.conv_kernel
        scale = 1.0 / math.sqrt(d)
        self.conv = [
            [rand_mat(self.rng, d, d, scale) for _ in range(k)]
            for _ in range(self.cfg.n_layers + 1)
        ]
        self.gates = [rand_mat(self.rng, d, d, scale) for _ in range(self.cfg.n_layers + 1)]

    def _causal_conv(self, seq, kernels):
        out = []
        k = len(kernels)
        for i in range(len(seq)):
            acc = zeros(self.cfg.d_model)
            for j in range(k):
                idx = i - j
                if idx >= 0:
                    acc = vec_add(acc, matvec(seq[idx], kernels[j]))
            out.append(acc)
        return out

    def forward(self, token_ids):
        x = self._embed(token_ids)
        for kernels, gate_w in zip(self.conv, self.gates):
            conv_out = self._causal_conv(x, kernels)
            next_x = []
            for h, c in zip(x, conv_out):
                gate = sigmoid_vec(matvec(h, gate_w))
                fused = vec_add(h, vec_mul(tanh_vec(c), gate))
                next_x.append(layer_norm(fused))
            x = next_x
        return [self._logits(h) for h in x]


class SimulatorMoEDecoder(BaseDecoderSLM):
    def __init__(self, seed, config):
        super().__init__(seed, config)
        d = self.cfg.d_model
        scale = 1.0 / math.sqrt(d)
        self.gate_w = rand_mat(self.rng, d, self.cfg.n_experts, scale)
        self.experts = []
        for _ in range(self.cfg.n_experts):
            self.experts.append(
                {
                    "w1": rand_mat(self.rng, d, d * self.cfg.ff_mult, scale),
                    "w2": rand_mat(self.rng, d * self.cfg.ff_mult, d, scale),
                }
            )

    def forward(self, token_ids):
        x = self._embed(token_ids)
        out = []
        for h in x:
            gates = softmax(matvec(h, self.gate_w))
            mixed = zeros(self.cfg.d_model)
            for i, exp in enumerate(self.experts):
                hidden = tanh_vec(matvec(h, exp["w1"]))
                exp_out = matvec(hidden, exp["w2"])
                mixed = vec_add(mixed, vec_scale(exp_out, gates[i]))
            fused = layer_norm(vec_add(h, mixed))
            out.append(self._logits(fused))
        return out


class ReflectorMemoryDecoder(BaseDecoderSLM):
    def __init__(self, seed, config):
        super().__init__(seed, config)
        d = self.cfg.d_model
        scale = 1.0 / math.sqrt(d)
        self.memory = rand_mat(self.rng, self.cfg.memory_slots, d, scale)
        self.wq = rand_mat(self.rng, d, d, scale)
        self.wk = rand_mat(self.rng, d, d, scale)
        self.wv = rand_mat(self.rng, d, d, scale)
        self.wf = rand_mat(self.rng, d, d, scale)

    def forward(self, token_ids):
        x = self._embed(token_ids)
        mem_k = [matvec(m, self.wk) for m in self.memory]
        mem_v = [matvec(m, self.wv) for m in self.memory]
        out = []
        for h in x:
            q = matvec(h, self.wq)
            scores = [dot(q, k) / math.sqrt(self.cfg.d_model) for k in mem_k]
            probs = softmax(scores)
            mem = zeros(self.cfg.d_model)
            for i, p in enumerate(probs):
                mem = vec_add(mem, vec_scale(mem_v[i], p))
            fused = layer_norm(vec_add(h, tanh_vec(matvec(mem, self.wf))))
            out.append(self._logits(fused))
        return out


def build_decoder(architecture_name, seed=7, config=None):
    cfg = config or DecoderConfig()
    if architecture_name == "hierarchical_instruction_transformer":
        return PlannerTransformerDecoder(seed=seed, config=cfg)
    if architecture_name == "deep_deliberation_recurrent_decoder":
        return ReasonerRecurrentDecoder(seed=seed, config=cfg)
    if architecture_name == "evidence_focused_text_cnn":
        return CriticConvDecoder(seed=seed, config=cfg)
    if architecture_name == "counterfactual_moe_decoder":
        return SimulatorMoEDecoder(seed=seed, config=cfg)
    if architecture_name == "meta_cognition_memory_augmented_decoder":
        return ReflectorMemoryDecoder(seed=seed, config=cfg)
    raise ValueError(f"Unknown architecture: {architecture_name}")
