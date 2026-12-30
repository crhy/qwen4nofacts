"""Round-trip check: repack random blocks, dequantize with gguf, report error per type."""
import numpy as np
from gguf.constants import GGMLQuantizationType
from gguf import dequantize
from gguf.quants import Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M
from gguf_prune import repack

rng = np.random.default_rng(0)
for t in (GGMLQuantizationType.Q8_0, GGMLQuantizationType.Q4_K, GGMLQuantizationType.Q5_K, GGMLQuantizationType.Q6_K,
          GGMLQuantizationType.IQ2_XXS, GGMLQuantizationType.IQ2_XS, GGMLQuantizationType.IQ2_S,
          GGMLQuantizationType.IQ3_XXS, GGMLQuantizationType.IQ3_S, GGMLQuantizationType.IQ1_M):
    cls = {GGMLQuantizationType.Q4_K: Q4_K, GGMLQuantizationType.Q5_K: Q5_K, GGMLQuantizationType.Q6_K: Q6_K,
           GGMLQuantizationType.IQ2_XXS: IQ2_XXS, GGMLQuantizationType.IQ2_XS: IQ2_XS, GGMLQuantizationType.IQ2_S: IQ2_S,
           GGMLQuantizationType.IQ3_XXS: IQ3_XXS, GGMLQuantizationType.IQ3_S: IQ3_S, GGMLQuantizationType.IQ1_M: IQ1_M}.get(t)
    if cls:
        cls.init_grid()
    from gguf.constants import GGML_QUANT_SIZES
    block = GGML_QUANT_SIZES[t][0]
    values = rng.normal(size=(64 * 256 // block, block)).astype(np.float32)
    packed = repack(values, t)
    back = dequantize(packed, t)
    err = np.abs(back - values)
    scale = np.abs(values).max()
    print(f"{t.name:9s} bytes {packed.shape[1]:4d}  max_err {err.max():.4f}  mean_err {err.mean():.4f}  rel_to_max {err.max()/scale:.3f}")