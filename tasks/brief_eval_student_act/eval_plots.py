"""
eval_plots.py — utility di plotting condivise per la fase di evaluation
(offline ACT + closed-loop rollout). Aggiunta ai 3 plot gia' esistenti
(plot_backbone_feature_map, plot_embedding_pca, plot_embedding_pca_plotly
in act_offline_metrics.py, NON toccati qui — questo file e' un'AGGIUNTA,
non un rimpiazzo).

Quattro blocchi, come discusso in chat:
  A. UMAP sull'embedding backbone — accanto a PCA, non al posto di PCA
     (PCA resta la baseline lineare gia' in uso; UMAP e' non-lineare e puo'
     separare strutture che PCA schiaccia — utile SOLO se hai label per
     colorare i punti, es. fase del task o active_units alto/basso, altrimenti
     e' un plot senza narrativa).
  B. Bar chart NRMSE per-dimensione con CI (seaborn) — legge le chiavi
     'test/reg/nrmse_per_dim/<nome>' gia' prodotte da regression_metrics().
  C. Bar chart SR per-fase (seaborn) — legge l'output di PhaseTracker.summary()
     (metrics.py), quindi popolato SOLO dal rollout closed-loop, non da
     questo script offline. Definito qui per riuso quando prepari
     evaluate_act_rollout.py.
  D. Radar/spider chart di confronto multi-assiale (Teacher / DAgger+BC / ACT)
     — per la tabella finale di tesi, popolato quando avrai i 3 set di numeri
     comparabili (stesso PhaseTracker/env di eval per tutti e tre, come gia'
     deciso). Con un solo modello passato, disegna comunque un poligono
     singolo (utile come sanity check del formato, non come confronto).
  E. Log su W&B come Table (non solo scalari) — se vuoi costruire un Report
     W&B con tabelle ordinabili/filtrabili invece di leggere JSON a mano.

Import pesanti (umap-learn, seaborn) sono GUARDATI: se assenti, la funzione
stampa un warning e ritorna None — stesso pattern gia' usato per plotly in
act_offline_metrics.py, nessuna eccezione che risale al chiamante.
"""

from __future__ import annotations

import torch


# --------------------------------------------------------------------------- #
# A. UMAP sull'embedding backbone
# --------------------------------------------------------------------------- #
def plot_embedding_umap(pooled: torch.Tensor, out_path, labels=None,
                         n_neighbors: int = 15, min_dist: float = 0.1) -> None:
    """pooled: (N, D) embedding gia' pool-ati (stesso tensore di
    plot_embedding_pca). labels: opzionale, (N,) array-like discreto/continuo
    per colorare i punti (es. fase raggiunta, active_units_frac del sample,
    split train/test) — SENZA labels il plot mostra solo la forma della
    nuvola, che UMAP tende a rendere "a blob separati" anche su rumore puro
    (artefatto noto della proiezione, non necessariamente struttura reale):
    interpretalo con cautela se non hai nulla da colorare.

    Richiede `pip install umap-learn`. Import guardato: se assente, warning
    e no-op, il resto della pipeline prosegue con la sola PCA."""
    try:
        import umap
    except Exception as e:  # noqa: BLE001
        print(f"[plot_embedding_umap][WARN] umap-learn non disponibile ({e}) — "
              f"salto, resta valida la PCA.")
        return

    import matplotlib.pyplot as plt

    x = pooled.detach().float().cpu().numpy()
    try:
        reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=2, random_state=42)
        proj = reducer.fit_transform(x)
    except Exception as e:  # noqa: BLE001 — plot diagnostico
        print(f"[plot_embedding_umap][WARN] UMAP fallita ({e}), salto il plot.")
        return

    fig, ax = plt.subplots(figsize=(5, 5))
    if labels is not None:
        sc = ax.scatter(proj[:, 0], proj[:, 1], c=labels, s=10, alpha=0.7, cmap="viridis")
        fig.colorbar(sc, ax=ax)
    else:
        ax.scatter(proj[:, 0], proj[:, 1], s=10, alpha=0.6)
    ax.set_title("Embedding backbone — proiezione UMAP (2D)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# B. Bar chart NRMSE per-dimensione, con CI bootstrap opzionale
# --------------------------------------------------------------------------- #
def plot_nrmse_per_dim_bar(nrmse_per_dim: dict[str, float], out_path,
                            ci_per_dim: dict[str, tuple[float, float]] | None = None,
                            title: str = "NRMSE per-dimensione (test set)") -> None:
    """nrmse_per_dim: {nome_giunto: valore}, es. estratto da
    metrics['test/reg/nrmse_per_dim/<nome>'] filtrando il prefisso.
    ci_per_dim: opzionale, {nome_giunto: (lo, hi)} — se assente, barre senza
    errorbar (comunque leggibile, solo meno rigoroso per la tesi).

    Richiede `pip install seaborn`. Import guardato."""
    try:
        import seaborn as sns
    except Exception as e:  # noqa: BLE001
        print(f"[plot_nrmse_per_dim_bar][WARN] seaborn non disponibile ({e}) — salto.")
        return

    import matplotlib.pyplot as plt

    names = list(nrmse_per_dim.keys())
    values = [nrmse_per_dim[n] for n in names]

    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.8), 4))
    sns.barplot(x=names, y=values, ax=ax, hue=names, palette="viridis", legend=False)

    if ci_per_dim is not None:
        errs_lo = [values[i] - ci_per_dim[n][0] for i, n in enumerate(names)]
        errs_hi = [ci_per_dim[n][1] - values[i] for i, n in enumerate(names)]
        ax.errorbar(range(len(names)), values, yerr=[errs_lo, errs_hi],
                     fmt="none", ecolor="black", capsize=3)

    ax.set_ylabel("NRMSE")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def bootstrap_ci_per_dim(pred: torch.Tensor, target: torch.Tensor, action_names,
                          n_boot: int = 200, ci: float = 0.95, seed: int = 42) -> dict[str, tuple[float, float]]:
    """CI bootstrap (percentile) per NRMSE per-dimensione, ricampionando i
    sample con reinserimento n_boot volte. Costa n_boot passate su (pred,
    target) gia' in memoria (nessun forward del modello) — economico anche
    con n_boot=200 su un test set di qualche migliaio di frame.

    NON reimplementa regression_metrics: ricalcola solo l'nrmse (formula
    identica) per efficienza, dato che qui serve solo quella colonna."""
    g = torch.Generator().manual_seed(seed)
    n = pred.shape[0]
    boot_vals = []
    for _ in range(n_boot):
        idx = torch.randint(0, n, (n,), generator=g)
        p, t = pred[idx], target[idx]
        err = p - t
        rmse = err.pow(2).mean(dim=0).sqrt()
        t_std = t.std(dim=0)
        nrmse = rmse / t_std.clamp(min=1e-6)
        boot_vals.append(nrmse)
    boot = torch.stack(boot_vals, dim=0)  # (n_boot, D)
    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    lo = torch.quantile(boot, lo_q, dim=0)
    hi = torch.quantile(boot, hi_q, dim=0)
    return {name: (float(lo[i]), float(hi[i])) for i, name in enumerate(action_names)}


# --------------------------------------------------------------------------- #
# C. Bar chart SR per-fase — per il rollout closed-loop (PhaseTracker)
# --------------------------------------------------------------------------- #
def plot_sr_per_phase_bar(sr_summary: dict[str, float], out_path,
                           prefix: str = "sr", title: str = "Success rate per fase") -> None:
    """sr_summary: output di PhaseTracker.summary() (metrics.py) — legge le
    chiavi f'{prefix}/{fase}' nell'ordine PHASES = (reach, touch, grasp, lift,
    release, place, success), evidenzia la fase di bottleneck se presente
    (f'{prefix}/bottleneck_stage_idx').

    NON chiamabile da evaluate_act_final.py (offline): richiede il rollout
    IsaacLab live. Riusala tale e quale in evaluate_act_rollout.py."""
    try:
        import seaborn as sns
    except Exception as e:  # noqa: BLE001
        print(f"[plot_sr_per_phase_bar][WARN] seaborn non disponibile ({e}) — salto.")
        return

    import matplotlib.pyplot as plt

    phases = ("reach", "touch", "grasp", "lift", "release", "place", "success")
    names = [p for p in phases if f"{prefix}/{p}" in sr_summary]
    values = [sr_summary[f"{prefix}/{p}"] for p in names]
    if not names:
        print(f"[plot_sr_per_phase_bar][WARN] nessuna chiave '{prefix}/<fase>' trovata, salto.")
        return

    bottleneck_idx = sr_summary.get(f"{prefix}/bottleneck_stage_idx")
    colors = ["darkorange" if (bottleneck_idx is not None and i == int(bottleneck_idx))
          else "steelblue" for i in range(len(names))]

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=names, y=values, ax=ax, hue=names, palette=colors, legend=False)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Success rate")
    ax.set_title(title + ("" if bottleneck_idx is None else " (arancione = bottleneck)")) #ax.set_title(title + ("" if bottleneck_idx is None else " (rosso = bottleneck)"))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# D. Radar/spider chart — confronto multi-assiale Teacher / DAgger+BC / ACT
# --------------------------------------------------------------------------- #
def plot_radar_comparison(series: dict[str, dict[str, float]], out_path,
                           title: str = "Confronto modelli") -> None:
    """series: {nome_modello: {asse: valore}} — TUTTI i modelli devono avere
    le STESSE chiavi asse (stessa unita'/scala per asse, altrimenti il radar
    e' fuorviante: un asse in [0,1] (SR) e uno in NRMSE (~0.1-1) sulla stessa
    scala visiva mente sulla forma). Se le scale sono eterogenee, normalizza
    PRIMA di chiamare questa funzione (es. min-max per asse sui 3 modelli),
    non qui dentro — la normalizzazione e' una scelta di analisi, non di
    plotting, e va dichiarata esplicitamente in tesi.

    Con un solo modello in `series` disegna comunque un poligono singolo:
    utile come sanity check del formato dati, NON come confronto (ovvio, ma
    esplicitato per evitare che finisca in tesi cosi').
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if not series:
        print("[plot_radar_comparison][WARN] series vuoto, salto.")
        return

    axes_names = list(next(iter(series.values())).keys())
    for name, vals in series.items():
        missing = set(axes_names) - set(vals.keys())
        if missing:
            print(f"[plot_radar_comparison][WARN] '{name}' manca degli assi {missing} — "
                  f"radar chart richiede le STESSE chiavi per tutti i modelli, salto.")
            return

    n = len(axes_names)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    for name, vals in series.items():
        values = [vals[a] for a in axes_names]
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=name)
        ax.fill(angles, values, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axes_names)
    ax.set_title(title)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# E. Log su W&B come Table (per Report ordinabili/filtrabili)
# --------------------------------------------------------------------------- #
def log_wandb_metrics_table(wandb_run, metrics: dict, key: str = "eval/metrics_table") -> None:
    """Logga `metrics` (dict piatto {chiave: valore}) come wandb.Table a due
    colonne (metric, value) invece che come scalari sparsi — utile per
    costruire un W&B Report con una tabella ordinabile/filtrabile invece di
    scorrere decine di pannelli scalari singoli.

    wandb_run: l'oggetto run gia' inizializzato (es. logger.wandb nel
    training script) — questa funzione NON chiama wandb.init(), non e'
    responsabile del ciclo di vita del run.
    Se wandb_run e' None (nessun logging attivo), no-op silenzioso."""
    if wandb_run is None:
        return
    try:
        import wandb
        rows = [[k, float(v)] for k, v in metrics.items()
                 if isinstance(v, (int, float)) and not isinstance(v, bool)]
        table = wandb.Table(columns=["metric", "value"], data=rows)
        wandb_run.log({key: table})
    except Exception as e:  # noqa: BLE001 — logging diagnostico, non deve bloccare l'eval
        print(f"[log_wandb_metrics_table][WARN] logging fallito ({e}), proseguo senza.")


def log_wandb_comparison_table(wandb_run, series: dict[str, dict[str, float]],
                                key: str = "eval/comparison_table") -> None:
    """Logga il confronto multi-modello (stessa struttura di
    plot_radar_comparison) come wandb.Table: una riga per modello, una
    colonna per asse — piu' comodo da ordinare/filtrare in un Report W&B
    rispetto al radar chart, complementare non alternativo."""
    if wandb_run is None:
        return
    try:
        import wandb
        axes_names = sorted({a for vals in series.values() for a in vals.keys()})
        columns = ["model"] + axes_names
        rows = [[name] + [vals.get(a, float("nan")) for a in axes_names]
                 for name, vals in series.items()]
        table = wandb.Table(columns=columns, data=rows)
        wandb_run.log({key: table})
    except Exception as e:  # noqa: BLE001
        print(f"[log_wandb_comparison_table][WARN] logging fallito ({e}), proseguo senza.")
