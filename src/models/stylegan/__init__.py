"""StyleGAN2 conditionnel avec ADA, en PyTorch pur (Phase 3)."""

from src.models.stylegan.augment import AdaptiveAugment
from src.models.stylegan.discriminator import Discriminator
from src.models.stylegan.generator import Generator, SynthesisNetwork, channel_plan
from src.models.stylegan.layers import set_noise_mode
from src.models.stylegan.mapping import ConditionEmbedding, MappingNetwork

__all__ = [
    "AdaptiveAugment",
    "ConditionEmbedding",
    "Discriminator",
    "Generator",
    "MappingNetwork",
    "SynthesisNetwork",
    "channel_plan",
    "set_noise_mode",
]
