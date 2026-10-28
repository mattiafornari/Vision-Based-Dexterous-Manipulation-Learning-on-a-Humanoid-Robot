import agile.algorithms.evaluation.report_generator as rg

_orig = rg.TrajectoryReportGenerator._generate_body_part_plots
def _patched(self, df, joint_indices, body_part, episode_id):
    import plotly.subplots as sp
    n = len(joint_indices)
    vs = min(0.02, 1 / (n - 1) * 0.9) if n > 1 else 0.02
    orig_make_subplots = sp.make_subplots
    sp.make_subplots = lambda *a, **k: orig_make_subplots(*a, **{**k, "vertical_spacing": vs})
    try:
        return _orig(self, df, joint_indices, body_part, episode_id)
    finally:
        sp.make_subplots = orig_make_subplots
rg.TrajectoryReportGenerator._generate_body_part_plots = _patched

from agile.algorithms.evaluation.report_generator import TrajectoryReportGenerator
gen = TrajectoryReportGenerator("/home/alberto/IsaacLab/logs/evaluation/Isaac-PickPlace-G1-InspireFTP-Student-v0_20260922_115637")
gen.generate_full_report(episode_ids="all", open_browser=False)