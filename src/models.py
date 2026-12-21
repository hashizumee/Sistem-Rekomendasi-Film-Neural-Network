"""Model Neural Collaborative Filtering (He dkk., 2017) dengan PyTorch.

- GMF   : Generalized Matrix Factorization  -> p_u (elementwise *) q_i -> Linear -> skor
- MLP   : concat(p_u, q_i) -> beberapa Dense+ReLU -> Linear -> skor
- NeuMF : gabungan GMF + MLP (embedding terpisah), keluaran keduanya
          di-concat lalu masuk ke lapisan prediksi akhir.
Semua model mengeluarkan logit; probabilitas = sigmoid(logit).
Loss: Binary Cross-Entropy (BCEWithLogitsLoss).
"""
import torch
import torch.nn as nn


def _init(module):
    if isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=0.01)
    elif isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


class GMF(nn.Module):
    def __init__(self, n_users, n_items, factors=32, **_):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, factors)
        self.item_emb = nn.Embedding(n_items, factors)
        self.out = nn.Linear(factors, 1)
        self.apply(_init)

    def features(self, u, i):
        return self.user_emb(u) * self.item_emb(i)

    def forward(self, u, i):
        return self.out(self.features(u, i)).squeeze(-1)


class MLP(nn.Module):
    """Menara MLP: lapisan tersembunyi = [2f, f, f/2] dengan embedding berukuran f.

    Dengan f = 32 (default): input 64 -> 64 -> 32 -> 16 -> 1.
    """

    def __init__(self, n_users, n_items, factors=32, dropout=0.0, **_):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, factors)
        self.item_emb = nn.Embedding(n_items, factors)
        sizes = [2 * factors, 2 * factors, factors, factors // 2]
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.tower = nn.Sequential(*layers)
        self.out_dim = sizes[-1]
        self.out = nn.Linear(self.out_dim, 1)
        self.apply(_init)

    def features(self, u, i):
        return self.tower(torch.cat([self.user_emb(u), self.item_emb(i)], dim=-1))

    def forward(self, u, i):
        return self.out(self.features(u, i)).squeeze(-1)


class NeuMF(nn.Module):
    def __init__(self, n_users, n_items, factors=32, dropout=0.0, **_):
        super().__init__()
        self.gmf = GMF(n_users, n_items, factors)
        self.mlp = MLP(n_users, n_items, factors, dropout)
        self.out = nn.Linear(factors + self.mlp.out_dim, 1)
        _init(self.out)

    def forward(self, u, i):
        h = torch.cat([self.gmf.features(u, i), self.mlp.features(u, i)], dim=-1)
        return self.out(h).squeeze(-1)

    @torch.no_grad()
    def load_pretrained(self, gmf: GMF, mlp: MLP, alpha: float = 0.5):
        """Inisialisasi NeuMF dari GMF & MLP terlatih (Persamaan 13, He dkk. 2017)."""
        self.gmf.load_state_dict(gmf.state_dict())
        self.mlp.load_state_dict(mlp.state_dict())
        self.out.weight.copy_(torch.cat([alpha * gmf.out.weight,
                                         (1 - alpha) * mlp.out.weight], dim=1))
        self.out.bias.copy_(alpha * gmf.out.bias + (1 - alpha) * mlp.out.bias)


MODELS = {"gmf": GMF, "mlp": MLP, "neumf": NeuMF}


def build_model(name, n_users, n_items, **kw):
    return MODELS[name](n_users, n_items, **kw)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
