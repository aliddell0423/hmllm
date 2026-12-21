from torch import nn, Tensor
from torch_backend.layers import LayerNorm, FeedForward
from torch_backend.attention import MultiHeadAttention, FusedMultiHeadAttention

class TransformerBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        expansion_factor: int = 4,
        fused_qkv: bool = False,
        optimized_attention: bool = False,
    ) -> None:
        super().__init__()
        attention_cls = (
            FusedMultiHeadAttention if fused_qkv else MultiHeadAttention
        )
        self.attention = attention_cls(
            embedding_dim,
            num_heads,
            optimized_attention=optimized_attention,
        )
        self.feed_forward = FeedForward(embedding_dim, expansion_factor)
        self.norm1 = LayerNorm(embedding_dim)
        self.norm2 = LayerNorm(embedding_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x