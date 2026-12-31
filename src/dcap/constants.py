"""Every constant used by the experiments, each with its source.

Rule (PLAN.md section 2): no number enters an experiment unless it is listed
here with a source. `status` is one of:
  primary    - vendor page / official repo, retrieved 2026-12-19
  secondary  - reproduced by a third party; re-check against primary before submission
  computed   - derived by formula from other listed constants
"""
from dataclasses import dataclass

TFLOPS = 1e12
GB = 1e9   # vendor datasheets use decimal units
TB = 1e12


@dataclass(frozen=True)
class GPU:
    name: str
    flops_peak: float   # dense FP16 tensor-core FLOP/s (datasheet value with sparsity, halved)
    bw_mem: float       # bytes/s
    hbm: float          # bytes (nameplate; E1 replaces with measured-free)
    source: str
    status: str


# Datasheet FP16 figures are quoted "with sparsity"; the datasheet footnote says
# specifications are 1/2 lower without sparsity (NVIDIA H100 datasheet, Cisco-hosted copy).
GPUS = [
    GPU("A100-80GB-SXM", 312 * TFLOPS, 2039 * GB, 80 * GB,
        "nvidia.com/en-us/data-center/a100 (FP16 Tensor Core 312 TFLOPS dense | 624 sparse; "
        "80GB HBM2e; 2,039 GB/s)", "primary"),
    GPU("H100-PCIe", 1513 / 2 * TFLOPS, 2.0 * TB, 80 * GB,
        "NVIDIA H100 datasheet (Cisco/MEGWARE/openzeka-hosted copies): FP16 1,513 TFLOPS with "
        "sparsity; 80GB; 2TB/s", "secondary"),
    GPU("H100-SXM", 1979 / 2 * TFLOPS, 3.35 * TB, 80 * GB,
        "nvidia.com/en-us/data-center/h100 (FP16 Tensor Core* 1,979 TFLOPS; 80GB; 3.35TB/s)",
        "primary"),
    GPU("H100-NVL", 1671 / 2 * TFLOPS, 3.9 * TB, 94 * GB,
        "nvidia.com/en-us/data-center/h100 (H100 NVL column: FP16 1,671 TFLOPS*; 94GB; 3.9TB/s)",
        "primary"),
    GPU("H200-SXM", 1979 / 2 * TFLOPS, 4.8 * TB, 141 * GB,
        "nvidia.com/en-us/data-center/h200 (141GB; 4.8TB/s; FP8 3,958 with sparsity). FP16 1,979 "
        "row seen only via StorageReview's copy of the NVIDIA table", "secondary"),
]


@dataclass(frozen=True)
class LLM:
    name: str
    n_layers: int
    h_q: int
    h_kv: int
    d_model: int
    d_ff: int
    vocab: int
    source: str
    status: str

    @property
    def d_head(self) -> int:
        return self.d_model // self.h_q

    @property
    def n_params(self) -> float:
        """Computed from architecture (gated MLP, untied embeddings, RMSNorm, no biases)."""
        d, kv = self.d_model, self.h_kv * self.d_head
        attn = 2 * d * d + 2 * d * kv
        mlp = 3 * d * self.d_ff
        per_layer = attn + mlp + 2 * d
        return self.n_layers * per_layer + 2 * self.vocab * d + d


_VIDUR = "microsoft/vidur @abae7f6 vidur/config/model_config.py (MIT)"
MODELS = [
    LLM("Llama-3-8B", 32, 32, 8, 4096, 14336, 128256,
        _VIDUR + "; cross-checked against Llama-3.1-8B config.json copies on Hugging Face "
        "(32 layers, 8 KV heads, hidden 4096, max_position_embeddings 131072)", "primary"),
    LLM("CodeLlama-34B", 48, 64, 8, 8192, 22016, 32768, _VIDUR, "primary"),
    LLM("Llama-3-70B", 80, 64, 8, 8192, 28672, 128256, _VIDUR, "primary"),
]

# Modelling conventions (PLAN.md section 4, items M1-M4). These are choices made
# for the paper because the filed spec leaves the quantity as an input.
BYTES_PER_WEIGHT = 2        # p_w, FP16
BYTES_PER_KV_ELEM = 2       # p, FP16
FLOPS_PER_TOKEN_PER_PARAM = 2  # M3: forward pass = 2N FLOPs/token (spec para 0104 uses 6ND for training)


# --- E3 pass 1 (kept out of MODELS so that E2 stays reproducible) ---
LLAMA2_7B = LLM("Llama-2-7b", 32, 32, 32, 4096, 11008, 32768, _VIDUR, "primary")
# Vidur's "a100" and "h100" profiles are mapped to these datasheet entries. Vidur's paper and docs
# do not name the H100 part consistently ("80GB H100 NVL"); the mapping is chosen because the
# measured A100/H100 ratios in the profiles (1.64 small batch, 3.22 large batch) match these
# entries and not the NVL or PCIe ones. See RESULTS.md, E3 a.
E3_GPU = {"a100": "A100-80GB-SXM", "h100": "H100-SXM"}

# --- E1 (kept out of GPUS so that E2 stays reproducible) ---
A100_PCIE = GPU("A100-80GB-PCIe", 312 * TFLOPS, 1935 * GB, 80 * GB,
                "nvidia.com/en-us/data-center/a100 (A100 80GB PCIe column: 80GB HBM2e; 1,935 GB/s; "
                "FP16 Tensor Core 312 TFLOPS dense)", "primary")
E1_GPUS = ["A100-80GB-SXM", "A100-80GB-PCIe", "H100-SXM", "H200-SXM"]
E1_MODEL = "Llama-3-8B"   # Llama-3.1-8B has the same layer, head and width figures (see MODELS)

# --- PLAN v2 (kept out of GPUS so that E2 stays reproducible) ---
# FP16 733 TFLOPS "with sparsity" is seen on the Supermicro and PNY copies of the NVIDIA L40S
# datasheet (PNY also prints 362.05 dense); NVIDIA's own page prints 1,466 TFLOPS (FP8, with
# sparsity), 48GB GDDR6 and 864GB/s. Same convention as above: with-sparsity figure, halved.
L40S = GPU("L40S", 733 / 2 * TFLOPS, 864 * GB, 48 * GB,
           "nvidia.com/en-eu/data-center/l40s (48GB GDDR6 with ECC; 864GB/s; Tensor 1,466 TFLOPS "
           "= FP8 with sparsity). FP16 733 TFLOPS with sparsity via Supermicro/PNY datasheet copies",
           "secondary")
V2_GPUS = ["H100-SXM", "L40S"]
V2_MODEL = "Llama-3-8B"


# --- Run L2a (Amendment 3, S-1): second model. Kept out of MODELS so earlier experiments stay reproducible.
# Checked 2026-12-24 on the Hugging Face model card and config of Qwen/Qwen2.5-7B-Instruct: 28 layers,
# width 3584, 28 query heads, 4 key-value heads, intermediate size 18944 (from a config.json copy),
# 7.61B parameters (6.53B without embeddings). Vocabulary 151,936 is the value that reproduces both
# parameter counts with this formula; it was not read from the config directly.
QWEN25_7B = LLM("Qwen2.5-7B-Instruct", 28, 28, 4, 3584, 18944, 151936,
                "huggingface.co/Qwen/Qwen2.5-7B-Instruct model card and config.json (Apache-2.0), read 2026-12-24", "robustness")
