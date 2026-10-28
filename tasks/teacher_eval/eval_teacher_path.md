# Patch — Eval teacher pick&place su `scripts/eval.py` (WBC-AGILE)

Stesso spirito di `PATCH.md` (v23): questo documento elenca le modifiche da
applicare a una copia locale di
[`scripts/eval.py`](https://github.com/nvidia-isaac/WBC-AGILE/blob/main/scripts/eval.py)
di WBC-AGILE per integrare le metriche custom domain-specific del task
pick&place. Il file risultante completo è fornito a parte
(`eval_teacher_pickplace.py`) — usa questo patch-doc per capire ESATTAMENTE
cosa cambia rispetto all'originale, o per riapplicare le modifiche se AGILE
aggiorna `eval.py` a monte.

**Nota sul nome file**: l'header del file incollato dice `"""Script to play
a checkpoint..."""` (docstring ereditata da `play.py`), ma il path indicato
è `scripts/eval.py` — è verosimilmente un fork di `play.py` rinominato
`eval.py` con docstring non aggiornata. Tutti i riferimenti sotto assumono
il CONTENUTO incollato in questa chat come base.

**Perché una copia e non una modifica in-place**: `eval.py` resta lo
strumento generico AGILE (motion-quality metrics, HTML report, export
policy) — invariato, riusabile su qualsiasi task futuro. Le metriche
pick&place sono specifiche di QUESTO task e vivono in un file a parte
(`eval_teacher_pickplace.py` + `pickplace_eval_metrics.py`), così un
eventuale aggiornamento upstream di `eval.py` non va in conflitto.

---

## 1. Nuovi import (in cima, dopo gli import esistenti)

```python
import sys
sys.path.insert(0, "/home/alberto/WBC-AGILE/agile/algorithms/rsl_rl")  # già presente

# >>> PICKPLACE EVAL ADDITION START
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # per trovare pickplace_eval_metrics.py
from pickplace_eval_metrics import PickPlaceMetricsCollector, PickPlaceEvalGeometry, JointGroup

# Import DIRETTO dal file env cfg — MAI dai default interni a rewards_viral_v26.py
# (default STALE confermati dal dump di config reale: Z_IN=0.728, INNER_R=0.08,
# usati tuttora dal reward `place`, ma NON dalle funzioni chiamate qui.
# Costanti correnti confermate: TABLE_REF_Z=0.72, CONTAINER_POS=(0.071,0.526,0.756),
# Z_IN=0.756, INNER_R=0.09).
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_g1_inspireftp_flat_env_cfg_new import (
    TABLE_REF_Z, CONTAINER_POS, Z_IN, INNER_R,
    _LEFT_ARM_JOINTS, _FINGER_JOINTS, _THUMB_JOINTS,
)
# Verifica il path del modulo sopra e correggilo secondo la struttura reale
# del pacchetto task nel tuo repo.

# Modulo reward confermato: rewards_viral_v26.py (import riga 71 di
# pickplace_g1_inspireftp_flat_env_cfg_new.py, confermato anche dal dump di
# configurazione dell'ambiente).
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace import (
    rewards_viral_v26 as R,
)
# >>> PICKPLACE EVAL ADDITION END
```

---

## 2. Nuovi argomenti CLI (accanto agli argomenti esistenti)

```python
# >>> PICKPLACE EVAL ADDITION START
parser.add_argument(
    "--eval_seed", type=int, default=None,
    help="Seed globale (torch/numpy/random) per riproducibilità dell'eval "
         "pick&place. Indipendente dal --seed di rsl_rl (che governa "
         "principalmente l'init della policy in training, non l'eval).",
)
parser.add_argument(
    "--pickplace_metrics_out", type=str, default=None,
    help="Path JSON di output per le metriche custom pick&place. "
         "Se omesso, default: <log_dir>/pickplace_metrics.json",
)
parser.add_argument(
    "--target_episodes", type=int, default=None,
    help="Numero totale di episodi da raccogliere per le metriche "
         "pick&place; il loop si interrompe appena raggiunto "
         "(indipendentemente da --num_steps).",
)
# >>> PICKPLACE EVAL ADDITION END
```

---

## 3. Seeding esplicito (subito dopo `args_cli = parser.parse_args()`, PRIMA di `AppLauncher`)

```python
args_cli = parser.parse_args()

# >>> PICKPLACE EVAL ADDITION START
if args_cli.eval_seed is not None:
    import random
    import numpy as np
    random.seed(args_cli.eval_seed)
    np.random.seed(args_cli.eval_seed)
    torch.manual_seed(args_cli.eval_seed)
    torch.cuda.manual_seed_all(args_cli.eval_seed)
    print(f"[INFO] Eval seed impostato: {args_cli.eval_seed}")
# >>> PICKPLACE EVAL ADDITION END

# always enable cameras to record video
if args_cli.video:
    ...
```

`torch` non è ancora importato a questo punto nello script originale (viene
importato dopo `AppLauncher`) — se serve, sposta l'import `torch` più in
alto, oppure sposta questo blocco subito dopo il blocco `import torch`
esistente più avanti nel file (funziona comunque, il seeding va fatto
prima della creazione dell'ambiente/rollout, non prima di `AppLauncher`).

---

## 4. Istanziare il collector (dentro `main()`, dopo la creazione di `env` e il caricamento di `policy`, prima del loop `while`)

```python
    # Load policy (supports both TorchScript and regular checkpoints)
    policy, ppo_runner = load_policy(resume_path, env, agent_cfg)

    # >>> PICKPLACE EVAL ADDITION START
    joint_groups = [
        JointGroup(name="arm", joint_names=_LEFT_ARM_JOINTS),
        JointGroup(name="hand", joint_names=_FINGER_JOINTS + _THUMB_JOINTS),
    ]
    geometry = PickPlaceEvalGeometry(
        table_ref_z=TABLE_REF_Z,
        container_pos=CONTAINER_POS,
        z_in=Z_IN,
        inner_r=INNER_R,
    )
    pickplace_collector = PickPlaceMetricsCollector(
        env=env,
        R_module=R,
        geometry=geometry,
        joint_groups=joint_groups,
        dt=env.unwrapped.step_dt,
        provenance={
            "checkpoint": str(resume_path),
            "task": args_cli.task,
            "eval_config": args_cli.eval_config,
            "eval_seed": args_cli.eval_seed,
            "num_envs": env.num_envs,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        verbose=True,
    )
    # >>> PICKPLACE EVAL ADDITION END
```

---

## 5. Nel loop di simulazione — osservare l'azione e raccogliere lo step

```python
            # agent stepping
            actions = policy(obs_tensor)
            # >>> PICKPLACE EVAL ADDITION: azione RAW pre-step, per action-rate/accel
            pickplace_collector.observe_action(actions)
            # env stepping
            obs, _, dones, extras = env.step(actions)
```

... e subito dopo il blocco esistente di gestione dello scheduler / `evaluator.collect(...)`:

```python
        if args_cli.run_evaluation:
            done = evaluator.collect(dones, extras)
            if done:
                break

        # >>> PICKPLACE EVAL ADDITION START
        pickplace_collector.step(dones, extras)
        if (
            args_cli.target_episodes is not None
            and pickplace_collector.num_episodes_done >= args_cli.target_episodes
        ):
            print(f"[INFO] Target episodi pick&place raggiunto "
                  f"({pickplace_collector.num_episodes_done}), interrompo.")
            break
        # >>> PICKPLACE EVAL ADDITION END
```

---

## 6. Concludere e salvare (dopo la sezione `if args_cli.run_evaluation: ... evaluator.conclude()`, prima di `env.close()`)

```python
    # >>> PICKPLACE EVAL ADDITION START
    pp_out = args_cli.pickplace_metrics_out or os.path.join(log_dir, "pickplace_metrics.json")
    pickplace_collector.conclude(out_path=pp_out)
    # >>> PICKPLACE EVAL ADDITION END

    # close the simulator
    env.close()
```

---

## Cosa NON cambia

- `PolicyEvaluator` nativo di AGILE (jerk/limit-violations generici,
  trajectory saving, HTML report) resta invariato e continua a girare in
  parallelo se passi `--run_evaluation --save_trajectories --generate_report`
  — le due pipeline sono indipendenti e complementari, non sostitutive.
- Export policy JIT/ONNX, IO descriptor, video recording, scheduler
  comandi random: tutto invariato.

## Cosa verificare prima del primo lancio (checklist)

1. Path del modulo env cfg per l'import delle costanti di geometria (§1) —
   dipende dalla struttura pacchetto del tuo repo. (Nome modulo reward e
   valori geometrici correnti confermati dal dump di configurazione reale:
   `rewards_viral_v26.py`, `TABLE_REF_Z=0.72`, `CONTAINER_POS=(0.071,0.526,0.756)`,
   `Z_IN=0.756`, `INNER_R=0.09`.)
2. `robot.data.joint_pos_limits` restituisce i limiti HARD o già scalati
   dal `soft_joint_pos_limit_factor`? Verifica con un print veloce contro
   `left_wrist_pitch_joint` (atteso ±1.614429558 rad se hard).
3. `extras["time_outs"]` è effettivamente esposto dal wrapper RSL-RL usato
   in questo fork? Se il warning "extras['time_outs'] assente" compare a
   runtime, il termination breakdown resta `unknown` ma tutto il resto
   delle metriche funziona comunque.