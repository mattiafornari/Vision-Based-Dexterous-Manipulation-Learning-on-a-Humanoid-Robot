"""
vision_student_teacher.py — adapter per rsl_rl.algorithms.Distillation.

Interfaccia richiesta (dedotta dal sorgente REALE di Distillation, non da doc):
    .act(obs) -> azione (chiamato ad ogni step di rollout)
    .act_inference(obs) -> azione (chiamato in update(), ricalcola sui dati bufferizzati)
    .evaluate(teacher_obs) -> azione teacher
    .reset(dones) -> reset stato interno per gli env terminati
    .detach_hidden_states(dones=None) -> no-op qui, non ricorrente
    .get_hidden_states() -> None qui
    .parameters() -> usato SIA per l'optimizer Adam SIA (via .student) per il
                     grad clipping — vedi nota sotto, e' il punto piu' delicato
    .student -> submodule usato da `clip_grad_norm_(self.policy.student.parameters(), ...)`

PUNTO CRITICO: Distillation crea l'optimizer con `optim.Adam(self.policy.parameters(), ...)`.
Se `.parameters()` (il metodo standard nn.Module) restituisse anche i 29M+
parametri del backbone DINOv3 frozen, Adam alloca comunque stato m/v per loro
(anche se requires_grad=False non e' garantito escluderli a seconda della
versione — piu' sicuro non registrarli affatto tra i parametri restituiti).
Per questo QUI si sovrascrive `.parameters()` per restituire SOLO i parametri
trainabili (proprio_enc + fuse_norm + head), e `.student` punta allo stesso
sottoinsieme: cosi' optimizer e grad-clip vedono esattamente lo stesso set.

Il backbone e il teacher JIT sono tenuti come attributi ma DELIBERATAMENTE non
come sotto-nn.Module "visibili" a .parameters() di default — vedi commenti.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..data.augment import VisualPipeline
from ..envs.sensor_delay import SensorChain
from ..envs.student_obs_cfg import STUDENT_NORM_EXCLUDE, STUDENT_OBS_DIM, STUDENT_OBS_SLICES
from ..models.backbone import DinoV3ConvNextBackbone
from ..models.normalizer import RunningNormalizer, build_exclude_mask
from .teacher import JitTeacher
from tensordict import TensorDictBase 


def _mlp(dims, act=nn.ELU, dropout=0.0):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(act())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class VisionStudentTeacher(nn.Module):
    is_recurrent = False   # letto da Distillation.__init__ per la logica di symmetry

    def __init__(
        self,
        num_actor_obs,       # posizionale obbligatorio: OnPolicyRunner chiama
        num_critic_obs,      # policy_class(num_obs, num_privileged_obs, num_actions, **policy_cfg).
        num_actions,         # Con obs_groups multi-modali (il nostro caso) num_actor_obs/
                             # num_critic_obs sono TensorDict vuoti, non int: IGNORATI di
                             # proposito, l'architettura usa le costanti fisse del progetto
                             # (STUDENT_OBS_DIM ecc.), unica fonte di verita'.
        teacher_path: str = "",          # nome ESATTO del campo in RslRlStudentTrainedTeacherCfg
        student_hidden_dims=None,        # accettato per compatibilita' di firma, non usato
                                          # (la nostra head ha architettura fissa con vision)
        activation: str = "elu",         # idem, non usato (sempre ELU)
        dropout_rate: float = 0.1,
        proprio_dim: int = STUDENT_OBS_DIM,
        proprio_hidden: int = 128,
        head_dims: tuple[int, ...] = (512, 256),
        enable_augment: bool = True,
        device: str | torch.device = "cuda",
        **_ignored,
    ):
        super().__init__()
        self.device = torch.device(device)
        action_dim = num_actions
        dropout = dropout_rate

        # --- backbone: NON un attributo nn.Module diretto, per tenerlo fuori da
        # .parameters()/.state_dict() di questa classe. E' frozen e gia' tracciato
        # separatamente (HuggingFace cache); non ha senso duplicarlo nel checkpoint
        # dello student ad ogni save.
        object.__setattr__(self, "_backbone", DinoV3ConvNextBackbone(device=self.device))
        self.vision = VisualPipeline(enable_augment=enable_augment).to(self.device)

        self.obs_norm = RunningNormalizer(
            proprio_dim,
            exclude_mask=build_exclude_mask(proprio_dim, STUDENT_OBS_SLICES, STUDENT_NORM_EXCLUDE),
        ).to(self.device)

        vis_dim = self._backbone.embed_dim
        proprio_enc = _mlp([proprio_dim, proprio_hidden, proprio_hidden]).to(self.device)
        fuse_norm = nn.LayerNorm(vis_dim + proprio_hidden).to(self.device)
        head = _mlp([vis_dim + proprio_hidden, *head_dims, action_dim], dropout=dropout).to(self.device)

        # .student = ESATTAMENTE i moduli trainabili, usato sia per il grad-clip
        # in Distillation.update() sia come sorgente di .parameters() qui sotto.
        self.history_len = _ignored.get("history_len", 2)
        head_in = (vis_dim + proprio_hidden) * self.history_len
        head = _mlp([head_in, *head_dims, action_dim], dropout=dropout).to(self.device)
        self.student = nn.ModuleDict({
            "proprio_enc": proprio_enc, "fuse_norm": fuse_norm, "head": head,
        })
        self._fused_dim = vis_dim + proprio_hidden
        self._hist: torch.Tensor | None = None
        self._sensors: SensorChain | None = None   # lazy, serve num_envs

        # --- teacher: oggetto plain Python (JitTeacher NON e' un nn.Module), quindi
        # assegnarlo come attributo non lo registra tra i submodule/parametri.
        # `learn()` del runner controlla ESPLICITAMENTE self.alg.policy.loaded_teacher
        # prima di partire (raise ValueError se False) — attributo obbligatorio,
        # non opzionale, confermato dal sorgente reale di OnPolicyRunner.
        self.loaded_teacher = False
        if teacher_path:
            object.__setattr__(self, "_teacher", JitTeacher(teacher_path, device=self.device))
            self.loaded_teacher = True
        else:
            object.__setattr__(self, "_teacher", None)

        self._hidden = None  # storage per reset(); non ricorrente, resta sempre None

    # ------------------------------------------------------------------ scoping
    def parameters(self, recurse: bool = True):
        """SOLO i parametri trainabili: e' quello che Distillation passa ad Adam."""
        return self.student.parameters(recurse=recurse)

    def named_parameters(self, *a, **kw):
        return self.student.named_parameters(*a, **kw)

    # ------------------------------------------------------------------- forward
    def _split_obs(self, obs):
        """obs e' quello che l'ObservationManager produce per il gruppo `policy`
        (nel nostro caso e' un dict/TensorDict con `student` e `vision`).
        Se la tua config usa nomi di gruppo diversi, aggiorna qui SOLO.
        """
        proprio = obs["student"] if "student" in obs else obs["policy"]
        rgb = obs["vision"]["rgb"] if "vision" in obs else obs["rgb"]
        return proprio, rgb

    def _forward(self, obs, update_norm: bool = False) -> torch.Tensor:
        proprio, rgb = self._split_obs(obs)
        img = self.vision(rgb)
        with torch.no_grad():
            vis = self._backbone(img)
        self._last_vis_embedding = vis.detach()
        if update_norm:
            self.obs_norm.update(proprio)
        p = self.obs_norm(proprio)
        pe = self.student["proprio_enc"](p)
        z = self.student["fuse_norm"](torch.cat([vis, pe], dim=-1))
        if self.history_len <= 1:
            return self.student["head"](z)
        n = z.shape[0]
        if self._hist is None or self._hist.shape[0] != n:
            self._hist = z.detach().unsqueeze(1).repeat(1, self.history_len, 1)
        else:
            self._hist = torch.cat([self._hist[:, 1:], z.detach().unsqueeze(1)], dim=1)
        stacked = torch.cat([self._hist[:, :-1].flatten(1), z], dim=-1)
        return self.student["head"](stacked)

    def act(self, obs) -> torch.Tensor:
        """UNICO punto che aggiorna le statistiche del normalizer E applica il
        sensor delay (frame-hold RGB, ritardo propriocettivo): e' il vero
        rollout, l'unico posto dove la catena sensore reale va simulata."""
        proprio, rgb = self._split_obs(obs)
        n = proprio.shape[0]
        if self._sensors is None or self._sensors.frame_hold.n != n:
            self._sensors = SensorChain(n, self.device, enabled=True)
        rgb_d, proprio_d = self._sensors.apply(rgb, proprio)
        # ASSUNZIONE DA VERIFICARE: obs potrebbe essere un TensorDict, non un
        # dict puro — lo spread **obs funziona se implementa il protocollo
        # Mapping (keys()/__getitem__), vero per TensorDictBase ma da
        # confermare col primo smoke test. Se fallisce, sostituire con
        # obs.set("student", proprio_d).set("vision", TensorDict({"rgb": rgb_d})).
        obs_delayed = {**obs, "student": proprio_d, "vision": {"rgb": rgb_d}}
        return self._forward(obs_delayed, update_norm=True)

    def act_inference(self, obs) -> torch.Tensor:
        """Chiamato da Distillation.update() (replay per il gradiente, stessi
        dati ripetuti per num_learning_epochs) e dalle eval periodiche
        (training_hooks, eval_student.py). MAI aggiornare le stats qui ne'
        applicare sensor delay: replay/eval devono essere puliti."""
        return self._forward(obs, update_norm=False)

    @torch.no_grad()
    def evaluate(self, teacher_obs) -> torch.Tensor:
        if self._teacher is None:
            raise RuntimeError("evaluate() chiamato ma il teacher non e' stato caricato "
                               "(loaded_teacher=False) — teacher_path mancante nella cfg.")
        if isinstance(teacher_obs, TensorDictBase):
            teacher_obs = teacher_obs["teacher"]   # spacchetta: JitTeacher vuole un tensore piatto
        return self._teacher(teacher_obs)

    # -------------------------------------------------------------- lifecycle
    def reset(self, dones=None, hidden_states=None):
        """Chiamato da Distillation in 3 contesti diversi, con semantica diversa:
        1. process_env_step(dones) -> azzera SOLO gli env appena terminati
        2. update(), inizio epoca: reset(hidden_states=self.last_hidden_states)
           -> ripristina la history al valore di fine rollout, altrimenti ogni
           epoca di replay ripartirebbe da una history stantia/mai risettata e
           la loss verrebbe calcolata su una finestra temporale disallineata
        3. update(), dentro il loop: reset(dones.view(-1)) -> come 1, durante il replay
        """
        if hidden_states is not None:
            self._hist = hidden_states.clone()
            return
        if dones is not None and self._hist is not None:
            ids = dones.view(-1).nonzero(as_tuple=False).flatten()
            if len(ids):
                self._hist[ids] = 0.0
                if self._sensors is not None:
                    self._sensors.reset(ids)

    def detach_hidden_states(self, dones=None):
        """Spezza il grafo autograd sulla history tra un gradient step e il
        successivo — senza questo, il backward accumulerebbe attraverso TUTTI
        gli step gia' ottimizzati (leak di memoria + BPTT non voluto, la nostra
        history e' un buffer feed-forward, non ricorrente addestrabile)."""
        if self._hist is not None:
            self._hist = self._hist.detach()

    def get_hidden_states(self):
        """Snapshot da ripristinare all'inizio dell'epoca successiva (vedi reset)."""
        return None if self._hist is None else self._hist.clone()

    def to(self, device):
        super().to(device)
        self._backbone.model.to(device)
        return self