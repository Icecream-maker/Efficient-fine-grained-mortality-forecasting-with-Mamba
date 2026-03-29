import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba


class MambaBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 2,
        expand: int = 2,
        dropout: float = 0.1,
        layer_scale_init: float = 1e-3, 
        use_layerscale: bool = True,   
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = Mamba(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.drop  = nn.Dropout(dropout)
        self.use_layerscale = use_layerscale  
        # LayerScale: per-channel gamma for stable deep training
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(d_model)) if use_layerscale else None  

    def forward(self, x):
        h = self.norm(x)
        h = self.mamba(h)
        h = self.drop(h)
        # broadcast gamma over (B, T, D)
        return x + (self.gamma * h if self.use_layerscale else h)  


class MortMamba(nn.Module):
    def __init__(
        self,
        seq_length: int,
        input_size:  int,
        d_model: int = 128,
        d_state: int = 64,
        d_conv: int = 2,     
        expand: int = 2,
        n_layers: int = 1,   
        dropout: float = 0.1,
        head_hidden: int = 128,
        output_size: int = 1,
        pool: str = "last",  
        layer_scale_init: float =  1e-3,  
        use_layerscale: bool = True,
    ):
        super().__init__()
        self.pool = pool
        self.in_proj = nn.Linear(input_size, d_model)
        self.blocks  = nn.ModuleList([
            MambaBlock(
                d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
                layer_scale_init=layer_scale_init,   
                use_layerscale=use_layerscale,       
            )
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)

        head_in = d_model if pool == "last" else (2 * d_model)

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, output_size),
        )

        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, input_size)
        h = self.in_proj(x)         
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)

        if self.pool == "last":
            z = h[:, -1, :]         
        else:
            z = torch.cat([h[:, -1, :], h.mean(dim=1)], dim=-1)  # (B, 2*d_model)

        y = self.head(z)            
        return y
