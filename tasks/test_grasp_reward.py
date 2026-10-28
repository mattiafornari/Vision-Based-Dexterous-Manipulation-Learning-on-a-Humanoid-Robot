# test_grasp_reward.py
# Lancia con: python test_grasp_reward.py
# Niente Isaac, niente GPU necessaria.
import torch

# ── copia diretta delle funzioni da rewards_step1.py ──────────────────────
_FINGERTIP_BODY_NAMES = (
    "L_index_intermediate",
    "L_middle_intermediate",
    "L_ring_intermediate",
    "L_pinky_intermediate",
    "L_thumb_distal",
)

def _opposition(p_tips, p_obj):
    """Stessa logica che andrà in grasp_force_closure."""
    p_thumb = p_tips[:, 4, :]
    p_opp   = p_tips[:, :2, :].mean(dim=1)
    v_t = p_thumb - p_obj
    v_o = p_opp   - p_obj
    cos = (v_t * v_o).sum(-1) / (v_t.norm(dim=-1) * v_o.norm(dim=-1) + 1e-6)
    return torch.clamp(-cos, 0.0, 1.0)

def _prox_term(p_tips, p_obj, gamma=5.0):
    dists = torch.norm(p_tips - p_obj.unsqueeze(1), dim=-1)
    return torch.exp(-gamma * dists.mean(dim=-1) ** 2)

# ── casi di test ──────────────────────────────────────────────────────────
p_obj = torch.tensor([[0.0, 0.0, 0.0]])   # oggetto all'origine

# CASO A: presa corretta — pollice da un lato, indice+medio dall'altro
p_tips_good = torch.tensor([[
    [-0.03,  0.0, 0.0],   # index
    [-0.03,  0.01, 0.0],  # middle
    [-0.03, -0.01, 0.0],  # ring
    [-0.03, -0.02, 0.0],  # pinky
    [ 0.03,  0.0, 0.0],   # thumb — opposto
]]).float()

# CASO B: pugno frontale — tutte le dita dallo stesso lato
p_tips_bad = torch.tensor([[
    [-0.03,  0.0,  0.0],
    [-0.03,  0.01, 0.0],
    [-0.03, -0.01, 0.0],
    [-0.03, -0.02, 0.0],
    [-0.03,  0.02, 0.0],  # thumb stesso lato
]]).float()

for label, p_tips in [("PRESA CORRETTA", p_tips_good), ("PUGNO FRONTALE", p_tips_bad)]:
    opp  = _opposition(p_tips, p_obj)
    prox = _prox_term(p_tips, p_obj)
    # simula contact_frac=1 (tutte le dita in contatto) per isolare solo opposizione
    contact_frac = torch.ones(1)
    grasp = 0.85 * contact_frac * opp + 0.15 * prox
    print(f"{label}: opposition={opp.item():.3f}  prox={prox.item():.3f}  grasp={grasp.item():.3f}")