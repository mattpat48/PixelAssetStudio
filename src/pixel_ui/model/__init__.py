"""Rectified-Flow 64x64 RGBA UI generative model components."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pixel_ui.model.flow_sampler import ModelBundle, load_model_bundle, sample_ui64
    from pixel_ui.model.text_encoder import TinyPromptEncoder
    from pixel_ui.model.tokenizer import PromptTokenizer
    from pixel_ui.model.trainer import TrainConfig, train_flow_model
    from pixel_ui.model.unet64 import ConditionalUNet64

__all__ = [
    "ConditionalUNet64",
    "ModelBundle",
    "PromptTokenizer",
    "TinyPromptEncoder",
    "TrainConfig",
    "load_model_bundle",
    "sample_ui64",
    "train_flow_model",
]


def __getattr__(name: str) -> Any:
    if name in ("ModelBundle", "load_model_bundle", "sample_ui64"):
        from pixel_ui.model import flow_sampler

        return getattr(flow_sampler, name)
    if name == "TinyPromptEncoder":
        from pixel_ui.model.text_encoder import TinyPromptEncoder

        return TinyPromptEncoder
    if name == "PromptTokenizer":
        from pixel_ui.model.tokenizer import PromptTokenizer

        return PromptTokenizer
    if name in ("TrainConfig", "train_flow_model"):
        from pixel_ui.model import trainer

        return getattr(trainer, name)
    if name == "ConditionalUNet64":
        from pixel_ui.model.unet64 import ConditionalUNet64

        return ConditionalUNet64
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
