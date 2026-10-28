"""
pickplace_eval_metrics.py — collector di metriche custom domain-specific per
la valutazione del teacher G1 + Inspire RH56DFTP (pick&place unimanuale),
pensato per essere usato ALL'INTERNO del loop di `eval_teacher_pickplace.py`
(fork di `scripts/eval.py` di WBC-AGILE — v. EVAL_TEACHER_PATCH.md).

PRINCIPIO GUIDA
---------------
Riuso 1:1 delle funzioni booleane/continue già definite e validate in
`rewards_viral_v26.py` (m_near, has_touched, m_thumb_grasp, m_lift, m_release,
success, grip, per_tip_force, tip_sdf, grasp_center, rsi_mode) come criteri
di fase. Zero soglie nuove inventate: i criteri di successo-per-fase usati
qui sono ESATTAMENTE quelli su cui la policy è stata ottimizzata (le stesse
metriche 1e-3/1e-2 già loggate su TensorBoard durante il training), quindi
non c'è drift tra "cosa il teacher ha imparato" e "cosa misuriamo qui".

NOTE — confermate contro il dump di configurazione reale dell'ambiente
------------------------------------------------------------------------
1. Modulo reward: `rewards_viral_v26.py`, import in
   `pickplace_g1_inspireftp_flat_env_cfg_new.py` riga 71
   (`from . import rewards_viral_v26 as R`). Confermato anche via dump di
   configurazione (tutti i `RewardsCfg.func` puntano a questo modulo).
2. Costanti di geometria — CONFERMATE dal dump di config reale (non più
   ipotesi): `TABLE_REF_Z=0.72`, `CONTAINER_POS=(0.071, 0.526, 0.756)`
   (3-tupla x,y,z_in), `Z_IN=0.756`, `INNER_R=0.09`. Sono ESATTAMENTE i
   parametri con cui sono configurati a runtime `success`, `m_lift`,
   `m_release`, `m_near`, `m_thumb_grasp`, `has_touched`, `lean` — cioè
   tutte le funzioni usate da questo collector. Non vanno mai prese dai
   default interni al modulo `rewards_viral_v26.py`, che sono STALE
   (`Z_IN=0.728`, `INNER_R=0.08`, `GOAL_XY=(0.035,0.420)`): quei default
   sono tuttora usati dal reward `place` (peso 25 in `RewardsCfg`, diverso
   da `success`!), MA `place()` non viene mai chiamata da questo
   collector — l'inconsistenza nota tra `place`/`success` (v. resoconto
   training §3.3/§10) non impatta le metriche qui calcolate.
3. `robot.data.joint_pos_limits`: verifica se restituisce i limiti HARD
   (da USD) o già scalati dal `soft_joint_pos_limit_factor=0.9`. Confronta
   il valore letto per `left_wrist_pitch_joint` con la tabella G1
   (±1.614429558 rad): se leggi ±1.453 (=1.614×0.9) stai leggendo i soft
   limits, non gli hard — in tal caso sostituisci con i valori hard-coded
   dalla tabella del produttore o con `robot.root_physx_view.get_dof_limits()`.
4. Termination breakdown: si assume che `extras["time_outs"]` (convenzione
   standard IsaacLab/RSL-RL) distingua `time_out` da `object_dropping` (le
   uniche due terminazioni in `TerminationsCfg`, entrambe `termination_type:
   neutral`, confermato dal dump). Se il fork AGILE non espone questa
   chiave, il breakdown fallback marca tutto come "unknown" e stampa un
   warning una tantum — non blocca la raccolta delle altre metriche.
5. Coppia applicata (`applied_torque`, post-clip PhysX) loggata per giunto,
   per gruppo, con confronto diretto a `effort_limit_sim` letto live
   dall'attuatore — verifica se il ceiling vincola mai il comando reale
   (v. discussione sim2real: 300 N·m generico su 'arms' vs limiti reali
   per-giunto ignoti, specie sul polso).
"""

from __future__ import annotations

import collections
import json
import os
import statistics
import time
from dataclasses import dataclass, field

import torch


# =============================================================================
# Config geometria/joint-groups — SOLO valori di riferimento. Nello script
# di eval, importare quelli VERI dal file env cfg (vedi warning §2 sopra).
# =============================================================================
@dataclass
class PickPlaceEvalGeometry:
    table_ref_z: float
    container_pos: tuple  # (x, y, z_in)
    z_in: float
    inner_r: float
    force_threshold: float = 0.25
    lift_thr: float = 0.21          # default m_lift
    near_thr: float = 0.02          # default m_near


@dataclass
class JointGroup:
    name: str
    joint_names: list


# =============================================================================
# Collector
# =============================================================================
class PickPlaceMetricsCollector:
    """Accumula metriche per-episodio e le aggrega a fine run.

    Uso previsto (dentro il loop di eval_teacher_pickplace.py):

        collector = PickPlaceMetricsCollector(env, R, geometry, joint_groups,
                                               dt=env.unwrapped.step_dt)
        ...
        while ...:
            actions = policy(obs)
            obs, _, dones, extras = env.step(actions)
            collector.step(dones, extras)
            if collector.num_episodes_done >= target_episodes:
                break
        summary = collector.conclude(out_path="pickplace_metrics_seedX.json")
    """

    PHASES = ("near", "touch", "thumb_grasp", "lift", "lift_sustained", "release", "success")

    def __init__(
        self,
        env,
        R_module,
        geometry: PickPlaceEvalGeometry,
        joint_groups: list[JointGroup],
        dt: float,
        lift_sustain_s: float = 2.0,
        grip_gate: float = 0.5,
        provenance: dict | None = None,
        verbose: bool = True,
    ):
        self.raw = env.unwrapped
        self.R = R_module
        self.geo = geometry
        self.dt = dt
        self.verbose = verbose
        self.provenance = provenance or {}
        self._warned_time_outs = False

        robot = self.raw.scene["robot"]
        device = robot.device
        self.device = device
        n = self.raw.num_envs
        self.num_envs = n

        # --- joint groups: id lookup + limiti hard (verificare! v. warning §3)
        self.groups = {}
        for g in joint_groups:
            ids = torch.tensor(
                [robot.data.joint_names.index(nm) for nm in g.joint_names],
                device=device, dtype=torch.long,
            )
            self.groups[g.name] = ids
        self.hard_limits = {
            g: robot.data.joint_pos_limits[:, ids, :].clone()
            for g, ids in self.groups.items()
        }

        # --- coppia applicata per giunto (post-clip PhysX): verifica se
        # effort_limit_sim vincola mai il comando, per gruppo/giunto
        self.group_joint_names = {g.name: g.joint_names for g in joint_groups}
        self._torque_max = {
            g: torch.zeros(ids.numel(), device=device) for g, ids in self.groups.items()
        }
        self._torque_sq_sum = {
            g: torch.zeros(ids.numel(), device=device) for g, ids in self.groups.items()
        }
        self._torque_steps = 0
        # ceiling di riferimento letta live dall'attuatore (per il check % saturazione)
        self._torque_ceiling = {}
        for g, ids in self.groups.items():
            actuator = None
            for act in robot.actuators.values():
                act_ids = getattr(act, "joint_indices", None)
                if act_ids is not None and set(ids.tolist()).issubset(set(act_ids.tolist())):
                    actuator = act
                    break
            if actuator is not None and hasattr(actuator, "effort_limit_sim"):
                lim = actuator.effort_limit_sim
                self._torque_ceiling[g] = lim[0, :].clone() if lim.dim() > 1 else lim.clone()
            else:
                self._torque_ceiling[g] = None

        self._lift_sustain_steps = max(1, round(lift_sustain_s / dt))

        # --- stato per-episodio (per-env)
        self._ever = {p: torch.zeros(n, dtype=torch.bool, device=device) for p in self.PHASES}
        self._lift_run = torch.zeros(n, dtype=torch.long, device=device)   # step consecutivi con lift attivo
        self._step_count = torch.zeros(n, dtype=torch.long, device=device)
        self._success_step = torch.full((n,), -1, dtype=torch.long, device=device)
        self._min_tip_sdf = torch.full((n,), float("inf"), device=device)
        self._grip_at_liftoff = torch.full((n,), float("nan"), device=device)
        self._lift_baseline_offset = torch.zeros(n, 3, device=device)
        self._has_lift_baseline = torch.zeros(n, dtype=torch.bool, device=device)
        self._max_slip = torch.zeros(n, device=device)
        self._dropped_after_lift = torch.zeros(n, dtype=torch.bool, device=device)

        # --- storia azioni/velocità per motion-quality (jerk/accel richiedono 3 campioni)
        self._act_hist = collections.deque(maxlen=3)
        self._vel_hist = {g: collections.deque(maxlen=3) for g in self.groups}

        # --- accumulatori globali (streaming, non per-episodio: RMS su tutti gli step)
        self._accel_sq_sum = {g: 0.0 for g in self.groups}
        self._jerk_sq_sum = {g: 0.0 for g in self.groups}
        self._motion_n = {g: 0 for g in self.groups}
        self._limit_viol_count = {g: 0 for g in self.groups}
        self._limit_sample_count = {g: 0 for g in self.groups}
        self._act_rate_sq_sum = 0.0
        self._act_accel_sq_sum = 0.0
        self._act_n = 0

        # --- output per-episodio
        self.episodes: list[dict] = []
        self.num_episodes_done = 0
        self._t0 = time.time()

    # ------------------------------------------------------------------ step
    def observe_action(self, raw_action: torch.Tensor):
        """Chiamare con l'azione RAW (pre-clamp reward) prodotta dalla policy,
        PRIMA di env.step(). Serve per action-rate/action-acceleration (AGILE
        §sim-to-real, regolarizzatori-come-metriche)."""
        self._act_hist.append(raw_action.detach().clone())
        if len(self._act_hist) >= 2:
            a0, a1 = self._act_hist[-2], self._act_hist[-1]
            rate = (a1 - a0)
            self._act_rate_sq_sum += rate.pow(2).sum(dim=-1).mean().item()
            self._act_n += 1
        if len(self._act_hist) == 3:
            a0, a1, a2 = self._act_hist
            accel = (a2 - 2 * a1 + a0)
            self._act_accel_sq_sum += accel.pow(2).sum(dim=-1).mean().item()

    def step(self, dones: torch.Tensor, extras: dict):
        """Chiamare ogni step, DOPO env.step()."""
        env = self.raw
        R = self.R
        geo = self.geo
        obj = env.scene["object"]
        robot = env.scene["robot"]

        # --- criteri di fase, riusati 1:1 da rewards_viral_v26 (zero soglie nuove)
        near_ok = R.m_near(env, thr=geo.near_thr).bool()
        touch_ok = R.has_touched(env, force_threshold=geo.force_threshold).bool()
        thumb_grasp_ok = R.m_thumb_grasp(env, force_threshold=geo.force_threshold).bool()
        lift_ok = R.m_lift(env, geo.table_ref_z, thr=geo.lift_thr).bool()
        release_ok = R.m_release(
            env, geo.container_pos, radius=geo.inner_r, force_threshold=geo.force_threshold
        ).bool()
        success_ok = R.success(env, geo.container_pos, z_in=geo.z_in, radius=geo.inner_r).bool()

        self._lift_run = torch.where(lift_ok, self._lift_run + 1, torch.zeros_like(self._lift_run))
        lift_sustained_ok = self._lift_run >= self._lift_sustain_steps

        newly_success = success_ok & (~self._ever["success"])
        self._success_step = torch.where(newly_success, self._step_count, self._success_step)

        self._ever["near"] |= near_ok
        self._ever["touch"] |= touch_ok
        self._ever["thumb_grasp"] |= thumb_grasp_ok
        self._ever["lift"] |= lift_ok
        self._ever["lift_sustained"] |= lift_sustained_ok
        self._ever["release"] |= release_ok
        self._ever["success"] |= success_ok

        # --- grip quality al momento del primo lift ("grip at lift-off")
        first_lift = lift_ok & (self._grip_at_liftoff.isnan())
        if first_lift.any():
            grip_now = R.grip(env)
            self._grip_at_liftoff = torch.where(first_lift, grip_now, self._grip_at_liftoff)

        # --- interpenetrazione fingertip (SDF negativo = dentro l'oggetto)
        sdf = R.tip_sdf(env, robot, obj)               # (n, 5)
        self._min_tip_sdf = torch.minimum(self._min_tip_sdf, sdf.amin(dim=-1))

        # --- slip oggetto-mano dal primo lift in poi (baseline al primo lift)
        gc = R.grasp_center(env, robot)                 # (n, 3)
        obj_pos = obj.data.root_pos_w
        offset = obj_pos - gc
        set_baseline = lift_ok & (~self._has_lift_baseline)
        if set_baseline.any():
            self._lift_baseline_offset = torch.where(
                set_baseline.unsqueeze(-1), offset, self._lift_baseline_offset
            )
            self._has_lift_baseline |= set_baseline
        active = self._has_lift_baseline & (~self._ever["success"])
        slip = (offset - self._lift_baseline_offset).norm(dim=-1)
        self._max_slip = torch.where(active, torch.maximum(self._max_slip, slip), self._max_slip)

        # --- drop SUL TAVOLO dopo il lift (vero fallimento) — DISTINTO dalla
        # discesa normale dentro il cesto (release rilascia sopra il target e
        # lascia cadere gli ultimi cm per gravità: comportamento voluto, non
        # un fallimento). La versione precedente controllava solo la quota Z
        # (vicino a table_ref_z), che NON basta a distinguere le due cose: un
        # falso "drop" scattava anche per oggetti scesi correttamente verso il
        # cesto, semplicemente perché la soglia Z non guardava la posizione
        # orizzontale. Fix: richiede ANCHE che l'oggetto sia fuori dall'area
        # del contenitore in XY (stesso raggio usato da success/m_release),
        # non solo vicino in quota.
        obj_xy = obj.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
        goal_xy = torch.tensor(geo.container_pos[:2], device=self.device)
        outside_container_xy = (obj_xy - goal_xy).norm(dim=-1) > geo.inner_r
        near_table_z = (obj.data.root_pos_w[:, 2] - geo.table_ref_z) < geo.near_thr
        self._dropped_after_lift |= (
            self._ever["lift"] & near_table_z & outside_container_xy & (~self._ever["success"])
        )

        # --- motion quality + coppia applicata, per-gruppo di giunti
        for g, ids in self.groups.items():
            vel = robot.data.joint_vel[:, ids]
            self._vel_hist[g].append(vel.clone())

            tau = robot.data.applied_torque[:, ids].abs()
            self._torque_max[g] = torch.maximum(self._torque_max[g], tau.amax(dim=0))
            self._torque_sq_sum[g] += tau.pow(2).sum(dim=0)

            if len(self._vel_hist[g]) == 3:
                v0, v1, v2 = self._vel_hist[g]
                a1 = (v1 - v0) / self.dt
                a2 = (v2 - v1) / self.dt
                jerk = (a2 - a1) / self.dt
                self._accel_sq_sum[g] += a2.pow(2).sum(dim=-1).mean().item()
                self._jerk_sq_sum[g] += jerk.pow(2).sum(dim=-1).mean().item()
                self._motion_n[g] += 1
            pos = robot.data.joint_pos[:, ids]
            lo, hi = self.hard_limits[g][..., 0], self.hard_limits[g][..., 1]
            viol = ((pos < lo) | (pos > hi)).float().sum().item()
            self._limit_viol_count[g] += viol
            self._limit_sample_count[g] += pos.numel()

        self._torque_steps += 1
        self._step_count += 1

        # --- fine episodio: leggi dones, finalizza, resetta stato per quegli env
        done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            time_outs = extras.get("time_outs", None)
            if time_outs is None and not self._warned_time_outs:
                print(
                    "[WARN][pickplace_eval_metrics] extras['time_outs'] assente: "
                    "termination breakdown segnato come 'unknown' per tutti gli episodi."
                )
                self._warned_time_outs = True
            self._finalize_episodes(done_ids, time_outs)
            self._reset_episode_state(done_ids)

    # --------------------------------------------------------------- finalize
    def _finalize_episodes(self, env_ids: torch.Tensor, time_outs):
        for i in env_ids.tolist():
            if time_outs is None:
                cause = "unknown"
            else:
                cause = "time_out" if bool(time_outs[i]) else "object_dropping"

            success = bool(self._ever["success"][i])
            self.episodes.append({
                "near": bool(self._ever["near"][i]),
                "touch": bool(self._ever["touch"][i]),
                "thumb_grasp": bool(self._ever["thumb_grasp"][i]),
                "lift": bool(self._ever["lift"][i]),
                "lift_sustained_2s": bool(self._ever["lift_sustained"][i]),
                "release": bool(self._ever["release"][i]),
                "success": success,
                "dropped_after_lift": bool(self._dropped_after_lift[i]),  # vero drop SUL TAVOLO (fuori dal cesto), non discesa normale dentro il cesto
                "termination_cause": cause,
                "cycle_time_s": (
                    self._success_step[i].item() * self.dt if success else None
                ),
                "min_tip_sdf_m": self._min_tip_sdf[i].item(),
                "grip_at_liftoff": (
                    None if torch.isnan(self._grip_at_liftoff[i]) else self._grip_at_liftoff[i].item()
                ),
                "grasp_slip_m": self._max_slip[i].item() if self._has_lift_baseline[i] else None,
                "episode_len_steps": self._step_count[i].item(),
            })
        self.num_episodes_done += env_ids.numel()
        if self.verbose:
            elapsed = time.time() - self._t0
            print(f"[pickplace_eval_metrics] episodi completati: {self.num_episodes_done} "
                  f"({elapsed:.0f}s trascorsi)")

    def _reset_episode_state(self, env_ids: torch.Tensor):
        for p in self.PHASES:
            self._ever[p][env_ids] = False
        self._lift_run[env_ids] = 0
        self._step_count[env_ids] = 0
        self._success_step[env_ids] = -1
        self._min_tip_sdf[env_ids] = float("inf")
        self._grip_at_liftoff[env_ids] = float("nan")
        self._lift_baseline_offset[env_ids] = 0.0
        self._has_lift_baseline[env_ids] = False
        self._max_slip[env_ids] = 0.0
        self._dropped_after_lift[env_ids] = False

    # ---------------------------------------------------------------- report
    def conclude(self, out_path: str | None = None) -> dict:
        n_ep = len(self.episodes)
        if n_ep == 0:
            print("[pickplace_eval_metrics] nessun episodio completato, nulla da aggregare.")
            return {}

        def rate(key):
            return sum(1 for e in self.episodes if e[key]) / n_ep

        cycle_times = [e["cycle_time_s"] for e in self.episodes if e["cycle_time_s"] is not None]
        grip_lo = [e["grip_at_liftoff"] for e in self.episodes if e["grip_at_liftoff"] is not None]
        slips = [e["grasp_slip_m"] for e in self.episodes if e["grasp_slip_m"] is not None]
        min_sdf = [e["min_tip_sdf_m"] for e in self.episodes]

        causes = collections.Counter(e["termination_cause"] for e in self.episodes)
        cause_frac = {k: v / n_ep for k, v in causes.items()}

        def _stats(vals):
            if not vals:
                return {"mean": None, "std": None, "n": 0}
            return {
                "mean": statistics.fmean(vals),
                "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
                "n": len(vals),
            }

        motion_quality = {}
        for g in self.groups:
            n_m = max(1, self._motion_n[g])
            n_lim = max(1, self._limit_sample_count[g])
            motion_quality[g] = {
                "joint_accel_rms": (self._accel_sq_sum[g] / n_m) ** 0.5,
                "joint_jerk_rms": (self._jerk_sq_sum[g] / n_m) ** 0.5,
                "limit_violation_rate": self._limit_viol_count[g] / n_lim,
            }

        # --- report coppia per-giunto (max/RMS assoluti + % del ceiling sim)
        torque_report = {}
        for g in self.groups:
            n_t = max(1, self._torque_steps * self.num_envs)
            rms = (self._torque_sq_sum[g] / n_t).sqrt().tolist()
            mx = self._torque_max[g].tolist()
            names = self.group_joint_names[g]
            ceiling = self._torque_ceiling[g]
            entry = {}
            for j, nm in enumerate(names):
                lim = float(ceiling[j]) if ceiling is not None else None
                entry[nm] = {
                    "max_Nm": mx[j],
                    "rms_Nm": rms[j],
                    "effort_limit_sim_Nm": lim,
                    "pct_of_limit": (mx[j] / lim * 100.0) if lim else None,
                }
            torque_report[g] = entry

        n_a = max(1, self._act_n)
        summary = {
            "provenance": self.provenance,
            "num_episodes": n_ep,
            "phase_success_rate": {p: rate(p if p != "lift_sustained" else "lift_sustained_2s")
                                    for p in ("near", "touch", "thumb_grasp", "lift", "release", "success")},
            "lift_sustained_2s_rate": rate("lift_sustained_2s"),
            "dropped_after_lift_rate": rate("dropped_after_lift"),
            "termination_breakdown": cause_frac,
            "cycle_time_s": _stats(cycle_times),
            "grip_at_liftoff": _stats(grip_lo),
            "grasp_slip_m": _stats(slips),
            "min_tip_sdf_m": _stats(min_sdf),
            "motion_quality": motion_quality,
            "torque_per_joint": torque_report,
            "action_rate_rms": (self._act_rate_sq_sum / n_a) ** 0.5,
            "action_accel_rms": (self._act_accel_sq_sum / n_a) ** 0.5,
        }

        if self.verbose:
            self._print_summary(summary)

        if out_path:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"[pickplace_eval_metrics] salvato: {out_path}")

        return summary

    @staticmethod
    def _print_summary(s: dict):
        print("\n" + "=" * 70)
        print("PICKPLACE TEACHER EVAL — riepilogo")
        print("=" * 70)
        print(f"Episodi valutati: {s['num_episodes']}")
        print("\nSuccess rate per fase:")
        for k, v in s["phase_success_rate"].items():
            print(f"  {k:<14} {v*100:6.1f}%")
        print(f"  {'lift_sustained_2s':<14} {s['lift_sustained_2s_rate']*100:6.1f}%")
        print(f"\nDrop SUL TAVOLO dopo il lift (fuori dal cesto): {s['dropped_after_lift_rate']*100:5.1f}%")
        print(f"Termination breakdown: {s['termination_breakdown']}")
        ct = s["cycle_time_s"]
        if ct["n"]:
            print(f"Cycle time (successi, n={ct['n']}): {ct['mean']:.2f}s ± {ct['std']:.2f}s")
        print("\nMotion quality (per gruppo di giunti):")
        for g, m in s["motion_quality"].items():
            print(f"  [{g}] jerk_rms={m['joint_jerk_rms']:.2f} rad/s^3  "
                  f"accel_rms={m['joint_accel_rms']:.2f} rad/s^2  "
                  f"limit_violation_rate={m['limit_violation_rate']*100:.3f}%")
        print(f"\nAction rate RMS: {s['action_rate_rms']:.4f}  "
              f"Action accel RMS: {s['action_accel_rms']:.4f}")

        print("\nCoppia applicata per giunto (max, % di effort_limit_sim):")
        for g, joints in s["torque_per_joint"].items():
            print(f"  [{g}]")
            for nm, v in joints.items():
                pct = f"{v['pct_of_limit']:.1f}%" if v["pct_of_limit"] is not None else "n/d"
                print(f"    {nm:<28} max={v['max_Nm']:7.3f} Nm  rms={v['rms_Nm']:6.3f} Nm  ({pct} del limite)")
        print("=" * 70 + "\n")