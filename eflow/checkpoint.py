"""Allowlisted metadata types in the published Lightning checkpoints."""
from collections import defaultdict
from typing import Any

from omegaconf import DictConfig, ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import Model
from transformers.models.bert.tokenization_bert import BasicTokenizer, BertTokenizer, WordpieceTokenizer
from transformers.models.gpt2.tokenization_gpt2_fast import GPT2TokenizerFast
from transformers.tokenization_utils import Trie


CHECKPOINT_GLOBALS = [
    DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, Any, defaultdict,
    dict, list, int, set, AddedToken, Tokenizer, Model, GPT2TokenizerFast,
    BertTokenizer, BasicTokenizer, WordpieceTokenizer, Trie,
]
