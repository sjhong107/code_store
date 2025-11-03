import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# -------------LOSS: attention 스무딩 (for training) ----------------

def laplacian_smooth_loss(alpha: torch.Tensor, edge_index: torch.Tensor, weight=None):
    # alpha: (N,K) -> 브랜치별 평균 또는 합산
    # 여기서는 모든 브랜치 평균으로 스무딩
    a = alpha.mean(dim=1)  # (N,)
    i, j = edge_index  # (E,), (E,)
    diff = a[i] - a[j]
    if weight is None:
        return (diff * diff).mean()
    return (weight * diff * diff).mean()

# ---------- NEW: 3D Fourier positional encoding ----------
class FourierPosEnc3D(nn.Module):
    def __init__(self, K: int = 4):
        """
        3D (n, x, y) -> [sin/cos] features
        output dim = 2 * 3 * K
        """
        super().__init__()
        self.K = K

    def forward(self, nxy01: torch.Tensor) -> torch.Tensor:
        # nxy01: (N,3) in [0,1]
        outs = []
        for k in range(self.K):
            w = (2 ** k) * math.pi
            for d in range(3):  # n,x,y
                t = nxy01[:, d:d+1]
                outs += [torch.sin(w * t), torch.cos(w * t)]
        return torch.cat(outs, dim=1)  # (N, 2*3*K)


# ---------- (원본) Gated Attention ----------
class Attn_Net_Gated(nn.Module):
    def __init__(self, L = 1024, D = 256, dropout = 0.0, n_classes = 1, model_size_wsi='small'):
        super(Attn_Net_Gated, self).__init__()
        if model_size_wsi == 'small':
            self.attention_a = [nn.Linear(L, D), nn.Tanh()]
            self.attention_b = [nn.Linear(L, D), nn.Sigmoid()]
        else:
            self.attention_a = nn.Sequential(
                nn.Linear(L, D), nn.ReLU(), nn.Linear(D, D), nn.Tanh()
            )
            self.attention_b = nn.Sequential(
                nn.Linear(L, D), nn.ReLU(), nn.Linear(D, D), nn.Sigmoid()
            )
        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)
        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        a = self.attention_a(x)  # (N, D)
        b = self.attention_b(x)  # (N, D)
        A = a.mul(b)             # (N, D)
        A = self.attention_c(A)  # (N, n_classes)
        return A, x


# ---------- NEW: 좌표 바이어스 모듈 (attention logit에 더함) ----------
class CoordBias(nn.Module):
    def __init__(self, pos_dim: int, d_hidden: int, K: int):
        """
        pos3d -> (N, K) bias
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(pos_dim, d_hidden),
            nn.Tanh(),
            nn.Linear(d_hidden, K)
        )

    def forward(self, pos3d):  # (N, pos_dim)
        return self.mlp(pos3d) # (N, K)


class ABMIL(nn.Module):
    def __init__(
        self,
        n_classes=4,
        model_size_wsi: str='small',
        dropout=0.0,
        mode='PFS',
        layer_norm=False,
        feat_size=1024,
        instance_norm=False,
        attention_branch=1,
        # ---- NEW (coords 관련) ----
        use_coords: bool = False,           # 좌표 사용 on/off
        coord_mode: str = 'concat',         # 'concat' or 'bias'
        fourier_K: int = 4,                 # Fourier 주파수 수
        pos_hidden: int = 128,              # 좌표 바이어스 MLP hidden
        sector_normalize: bool = True       # 섹터별 [x,y] 정규화 여부
    ):
        super(ABMIL, self).__init__()
        self.n_classes = n_classes
        self.size_dict_WSI = {"small": [feat_size, feat_size], "big": [feat_size, 768, feat_size]}
        self.mode = mode
        self.layer_norm = layer_norm
        self.instance_norm = instance_norm
        self.attention_branch = attention_branch

        # ---- NEW: coords 옵션 저장 ----
        self.use_coords = use_coords
        self.coord_mode = coord_mode  # 'concat' or 'bias'
        self.sector_normalize = sector_normalize

        # 공통 포지셔널 인코더
        self.posenc = FourierPosEnc3D(K=fourier_K)
        self.pos_dim = 2 * 3 * fourier_K  # 2*3*K

        # ---- FC Layer over WSI bag ----
        size = self.size_dict_WSI[model_size_wsi]
        if model_size_wsi == 'small':
            fc = [nn.Linear(size[0], size[1]), nn.ReLU()]
        else:
            fc = [nn.Linear(size[0], size[1]), nn.ReLU(), nn.Linear(size[1], size[2]), nn.ReLU()]
        fc.append(nn.Dropout(0.25))
        self.wsi_net = nn.Sequential(*fc)

        # InstanceNorm (안 쓰면 pass)
        self.instancenorm = nn.InstanceNorm1d(feat_size, affine=False)

        # ---- NEW: concat-fusion을 위한 투입부 ----
        # concat 시 feats(D) + pos_proj(pos_hidden) -> fuse -> D 로 되돌림
        if self.use_coords and self.coord_mode == 'concat':
            self.pos_proj = nn.Linear(self.pos_dim, pos_hidden)
            self.fuse = nn.Linear(feat_size + pos_hidden, feat_size)

        # Path Attention Head (입력 차원은 feat_size로 유지)
        self.path_attention_head = Attn_Net_Gated(
            L=feat_size, D=feat_size, dropout=dropout,
            n_classes=attention_branch, model_size_wsi=model_size_wsi
        )

        # ---- NEW: bias 모드라면 좌표 바이어스 헤드 준비 ----
        if self.use_coords and self.coord_mode == 'bias':
            self.coord_bias = CoordBias(pos_dim=self.pos_dim, d_hidden=pos_hidden, K=attention_branch)

        # LayerNorm & rho
        self.norm = nn.LayerNorm(feat_size)
        if model_size_wsi == 'small':
            self.path_rho = nn.Sequential(
                *[nn.Linear(size[1], size[1]), nn.ReLU(), nn.Dropout(dropout)]
            )
        else:
            self.path_rho = nn.Sequential(
                *[nn.Linear(size[0], size[1]), nn.ReLU(), nn.Dropout(dropout),
                  nn.Linear(size[1], size[2]), nn.ReLU(), nn.Dropout(dropout)]
            )

        # Classifiers
        self.classifier = nn.Linear(feat_size, n_classes)
        self.binary_classifier = nn.Linear(feat_size, 2)  # 2-class

    # ---------- NEW: 좌표 정규화 유틸 ----------
    @torch.no_grad()
    def _normalize_coords(self, coords: torch.Tensor) -> torch.Tensor:
        """
        coords: (N,3) with columns [n, x, y] in raw units
        return: (N,3) in [0,1]
        """
        nxy = coords.clone().float()
        if self.sector_normalize:
            # 섹터별로 x,y를 0~1 정규화, n은 글로벌 0~1
            n_min, n_max = nxy[:,0].min(), nxy[:,0].max()
            den = (n_max - n_min).clamp_min(1e-6)
            nxy[:,0] = (nxy[:,0] - n_min) / den
            # 섹터별 x,y
            unique_n = torch.unique(coords[:,0].long())
            for s in unique_n:
                m = (coords[:,0].long() == s)
                if m.sum() == 0: 
                    continue
                xy = nxy[m, 1:3]
                xy_min = xy.min(dim=0).values
                xy_max = xy.max(dim=0).values
                xy_den = (xy_max - xy_min).clamp_min(1e-6)
                nxy[m, 1:3] = (xy - xy_min) / xy_den
        else:
            for k in range(3):
                vmin = nxy[:,k].min()
                vmax = nxy[:,k].max()
                den = (vmax - vmin).clamp_min(1e-6)
                nxy[:,k] = (nxy[:,k] - vmin) / den
        return nxy

    def forward(self, x, coords: torch.Tensor = None):
        """
        x: (B, N, d)  (B는 1 가정)
        coords: (N,3) with columns [n, x, y]  (옵션)
        """
        B, N, d = x.size(0), x.size(1), x.size(2)
        assert B == 1, "Current implementation assumes batch_size=1 for MIL."

        x_reshaped = x.view(-1, d)  # (N, d)
        
        # --- coords 안전 처리 ---
        if coords is not None:
            # 허용 shape: (N,3) or (1,N,3)
            if coords.dim() == 3:
                # (B,N,3) -> (N,3)
                coords = coords.squeeze(0)
            if coords.dim() != 2 or coords.size(-1) != 3:
                raise ValueError(f"coords must be (N,3); got {tuple(coords.shape)}")
            coords = coords.to(x_reshaped.device).float()
            
        # ---- NEW: pos3d 준비 ----
        use_pos = (self.use_coords and coords is not None)
        if use_pos:
            # coords: (N,3)
            with torch.no_grad():
                nxy01 = self._normalize_coords(coords.to(x_reshaped.device))  # (N,3) in [0,1]
            pos3d = self.posenc(nxy01)  # (N, pos_dim)
        else:
            pos3d = None

        # ---- (선택) InstanceNorm ----
        # if self.instance_norm: ... (원 코드 유지)

        # ---- 방법 A: concat-fusion ----
        if use_pos and self.coord_mode == 'concat':
            pos_feat = self.pos_proj(pos3d)                      # (N, pos_hidden)
            x_in = torch.cat([x_reshaped, pos_feat], dim=1)      # (N, d+pos_hidden)
            x_in = self.fuse(x_in)                                # (N, d) 로 복귀
        else:
            x_in = x_reshaped

        # token encoder
        h_tokens = self.wsi_net(x_in)  # (N, D=feat_size)

        # ---- Attention (기본) ----
        A_path, _ = self.path_attention_head(h_tokens)  # (N, K)
        K = A_path.size(1)

        # ---- 방법 B: attention bias ----
        if use_pos and self.coord_mode == 'bias':
            A_bias = self.coord_bias(pos3d)             # (N, K)
            A_path = A_path + A_bias

        # softmax over instances
        A_path = F.softmax(A_path, dim=0)              # (N, K)

        # class-specific pooling
        H = torch.matmul(A_path.transpose(1, 0), h_tokens)  # (K, D)

        if self.layer_norm:
            H = torch.stack([F.layer_norm(H[k], H[k].shape) for k in range(K)], dim=0)

        H = self.path_rho(H)  # (K, D)

        attention_scores = {'path': A_path}  # (N, K)

        if self.mode == 'binary':
            W = self.binary_classifier.weight  # (2, D)
            b = self.binary_classifier.bias    # (2,)
            logits = (H * W).sum(dim=1) + b    # (K,)  (K==2 가정)
            logits = logits.unsqueeze(0)       # (1, 2)
            probs = F.softmax(logits, dim=1)
            pred = torch.argmax(logits, dim=1) # (1,)
            return logits, probs, pred, attention_scores
        else:
            assert K == self.n_classes, "Set attention_branch == n_classes for class-specific pooling."
            W = self.classifier.weight  # (C, D)
            b = self.classifier.bias    # (C,)
            logits = (H * W).sum(dim=1) + b  # (C,)
            logits = logits.unsqueeze(0)     # (1, C)
            Y_hat = torch.topk(logits, 1, dim=1)[1]
            hazards = torch.sigmoid(logits)
            S = torch.cumprod(1 - hazards, dim=1)
            return hazards, S, Y_hat, attention_scores
