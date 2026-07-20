"""Train a TopK SAE on gemma-4-E2B-it layer 12 residuals (MPS, overnight).

Recipe mirrors decoderesearch/gemma-4-saes where sensible (AutoModel hooks,
chanind pretokenized pile dataset, exclude special tokens) but trains on the
IT model directly, at the layer our sweeps identified as the workspace
code's causal peak. 16k width, k=64, 40M tokens, 4 checkpoints.

Output: checkpoints under out/sae-l12/.
"""
import torch

from sae_lens import (
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    LoggingConfig,
    TopKTrainingSAEConfig,
)

# Defensive: the runner copies model_from_pretrained_kwargs (which can hold a
# torch.dtype) into SAE metadata, and checkpoint saving json.dumps it. A raw
# torch.dtype there is not JSON-serializable and crashed two overnight runs at
# the first checkpoint. Stringify any torch.dtype anywhere in the metadata
# before serialization. In-process only; touches no installed files.
from sae_lens.saes.sae import SAEMetadata as _SAEMetadata


def _sanitize_dtypes(obj):
    if isinstance(obj, torch.dtype):
        return str(obj).replace("torch.", "")
    if isinstance(obj, dict):
        return {k: _sanitize_dtypes(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_sanitize_dtypes(v) for v in obj)
    return obj


_orig_to_dict = _SAEMetadata.to_dict
_SAEMetadata.to_dict = lambda self: _sanitize_dtypes(_orig_to_dict(self))

cfg = LanguageModelSAERunnerConfig(
    model_name="unsloth/gemma-4-E2B-it",
    model_class_name="AutoModelForCausalLM",
    hook_name="model.language_model.layers.12",
    dataset_path="chanind/pile-uncopyrighted-gemma-4-1024-abbrv-2B",
    is_dataset_tokenized=True,
    context_size=1024,
    prepend_bos=True,
    exclude_special_tokens=True,
    training_tokens=30_000_000,
    train_batch_size_tokens=4096,
    store_batch_size_prompts=8,
    device="mps",
    act_store_device="cpu",
    dtype="float32",
    model_from_pretrained_kwargs={"dtype": "bfloat16"},
    checkpoint_path="out/sae-l12",
    n_checkpoints=4,
    logger=LoggingConfig(log_to_wandb=False),
    seed=0,
    sae=TopKTrainingSAEConfig(
        d_in=1536,
        d_sae=16384,
        k=64,
        device="mps",
    ),
)

if __name__ == "__main__":
    runner = LanguageModelSAETrainingRunner(cfg)
    sae = runner.run()
    print("SAE TRAINING DONE", flush=True)
