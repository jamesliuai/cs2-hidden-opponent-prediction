"""Experiment stages shared by the privileged-token track and the visual track.

A *track* is one observation modality over one map: the replay store, its episode table and a
per-frame detection read-out used only by heuristic / adapted baselines. Every stage writes its
evaluations through :mod:`cs2ab.evaluation.registry`, so tables and intervals are rebuilt from
stored per-episode statistics, never from console output.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cs2ab.baselines import schedules as S
from cs2ab.baselines.priors import Persistence, TimePrior, TransitionFilter
from cs2ab.data_adapter.episodes import EpisodeTable
from cs2ab.evaluation.registry import load_result, log_event, save_result
from cs2ab.evaluation.rollout import Clairvoyant, VisibilityOracle, evaluate, rollout
from cs2ab.models.observer import BeliefObserver, ObserverConfig
from cs2ab.baselines.prior_work import (GlanceState, MVSelectNet, QPolicy, QTrainConfig, SchedulerNet, SchedulerState, _StaleState,
                                        train_q_selector)
from cs2ab.models.selector import (BOOK_DIM, PerCameraPolicy, ScoredPolicy, Scorer, SelectorConfig, SightConfig, SlotFeatures, SlotScorer,
                                   bookkeeping_features, memory_features, train_gain_selector, train_sight_selector)
from cs2ab.models.train import TrainConfig, train_observer
from cs2ab.paths import FEATURES, RUNS, ensure
from cs2ab.replay.env import ReplayStore
from cs2ab.replay.sensors import beacon_tokens, privileged_tokens, state_reference_tokens, token_layout


RESUME = True          # reuse stored evaluations / checkpoints instead of recomputing them (scripts expose --force)
REEVAL = False         # recompute stored evaluations while still reusing trained checkpoints (scripts expose --reeval)
EVAL_SPLIT = "test"    # split scored by run_eval; smoke configurations set "val" and never touch the test split
EVIDENCE_TAUS = (0.25, 4.0, 16.0, 64.0, 256.0)

OBSERVERS = {
    # name: (config overrides, description)
    "evgru": (dict(memory="gru", trace_taus=EVIDENCE_TAUS, trace_dropout=0.3), "GRU + leaky evidence memory, persistence-initialised (main observer)"),
    "evgru_noinit": (dict(memory="gru", trace_taus=EVIDENCE_TAUS, trace_dropout=0.3, det_start=-1), "same, evidence memory learned from a random initialisation"),
    "gru": (dict(memory="gru"), "GRU only"),
    "evframe": (dict(memory="frame", trace_taus=EVIDENCE_TAUS, trace_dropout=0.3), "evidence memory only (no recurrent state)"),
    "window8": (dict(memory="window", window=8), "2-second window, no long-term memory"),
    "frame": (dict(memory="frame"), "current step only, no memory"),
    "evgru_all5": (dict(memory="gru", trace_taus=EVIDENCE_TAUS, trace_dropout=0.3), "main observer, trained and selected with all five feeds at every step (specialist)"),
    "evgru_rr1": (dict(memory="gru", trace_taus=EVIDENCE_TAUS, trace_dropout=0.3), "main observer, trained and selected with one feed per step in rotation (specialist)"),
    "evgru_all5_ft": (dict(memory="gru", trace_taus=EVIDENCE_TAUS, trace_dropout=0.3), "main observer, fine-tuned and selected with all five feeds at every step (specialist)"),
    "evgru_rr1_ft": (dict(memory="gru", trace_taus=EVIDENCE_TAUS, trace_dropout=0.3), "main observer, fine-tuned and selected with one feed per step in rotation (specialist)"),
}
# Observers trained on ONE acquisition schedule instead of the mixture; their checkpoint is selected on that schedule too.
# They answer whether the general observer understates what a system built for a single setting would reach.
TRAIN_SCHEDULE = {"evgru_all5": "all", "evgru_rr1": "rr1", "evgru_all5_ft": "all", "evgru_rr1_ft": "rr1"}
# Specialists that start from a trained observer (name -> the observer they start from) and are fine-tuned on their one
# schedule with a small learning rate and frequent validation. The starting weights are a candidate checkpoint, so on the
# validation rounds of its schedule a fine-tuned specialist is never worse than the observer it started from. (Specialists
# trained from a random initialisation overfit within 500 steps on the development map and ended up worse than the general
# observer in their own setting, which makes them a weak check.)
FINE_TUNE = {"evgru_all5_ft": "evgru", "evgru_rr1_ft": "evgru"}
FINE_TUNE_TRAIN = dict(steps=1500, lr=3e-4, warmup=50, eval_every=100, patience=500)


@dataclass
class Track:
    name: str
    map_name: str
    table: EpisodeTable
    store: ReplayStore
    detect_fn: object          # last purchased payload [..., D] -> detection strength [...]
    privileged: bool
    suffix: str = ""           # separates smoke / ablation runs in the registry
    det_start: int = -1        # first payload column of the per-region sighting values (-1: the payload has none)

    @property
    def experiment(self) -> str:
        return f"{self.name}{self.suffix}/{self.map_name}"


def load_track(map_name: str, track: str, device: str = "cuda") -> Track:
    table = EpisodeTable.load(map_name)
    layout = token_layout(int(table.k))
    if track.startswith("priv_"):
        variant = track[len("priv_"):]
        payload = privileged_tokens(table, variant)
        if variant == "full":
            detect = lambda p: p[..., layout["nvis"]] * 5.0                                       # noqa: E731
        elif variant == "det":
            detect = lambda p: p[..., -1] * 5.0                                                   # noqa: E731
        else:
            detect = lambda p: torch.zeros(p.shape[:-1], device=p.device)                        # noqa: E731
        privileged = True
    elif track == "state":
        payload, detect, privileged = state_reference_tokens(table), (lambda p: p.sum(-1)), True
    elif track == "ctrl_beacon":
        # positive control for selection: one feed at a time reports every living opponent (see ``beacon_tokens``)
        payload, shown, _ = beacon_tokens(table)
        table.shown_override = shown                 # private labels (hindsight oracle, reward labels) follow the control's frames
        detect, privileged = (lambda p: p[..., layout["nvis"]] * 5.0), True
    elif track.startswith("vis_"):
        from cs2ab.data_adapter.features import load_visual_payload

        payload, detect = load_visual_payload(table, track[len("vis_"):])
        privileged = False
    else:
        raise ValueError(track)
    store = ReplayStore(table, payload, track, device=device)
    store.detect_fn = detect            # read-out of a PURCHASED frame, used by heuristic / adapted baselines
    det_start = {"priv_full": layout["det"].start, "priv_det": 0, "ctrl_beacon": layout["det"].start}.get(track, -1)
    if track.startswith("vis_") and not track.endswith("_cls"):
        det_start = layout["det"].start
    return Track(track, map_name, table, store, detect, privileged, det_start=det_start)


def release_memory() -> None:
    """Hand cached memory back after a training or a stored evaluation.

    The GPU allocator otherwise keeps the largest amount a process ever needed (a training batch, a selector's training set) for the
    rest of the run. Several runs share one GPU here, and what does not fit is moved to system memory by the driver. Releasing the
    cache changes no number.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------------------
def model_dir(track: Track) -> Path:
    return ensure(RUNS / track.experiment / "models")


def save_observer(track: Track, name: str, observer: BeliefObserver, history: dict) -> None:
    torch.save({"state": observer.state_dict(), "config": observer.cfg.__dict__, "history": history}, model_dir(track) / f"{name}.pt")


def load_observer(track: Track, name: str) -> BeliefObserver | None:
    path = model_dir(track) / f"{name}.pt"
    if not path.exists():
        return None
    blob = torch.load(path, map_location=track.store.device, weights_only=False)
    observer = BeliefObserver(ObserverConfig(**blob["config"])).to(track.store.device)
    observer.load_state_dict(blob["state"])
    return observer.eval()


def observer_config(track: Track, prior: TimePrior, memory: str = "gru", **overrides) -> ObserverConfig:
    base = dict(obs_dim=track.store.dim, k=int(track.table.k), memory=memory, hidden=384, slot_dim=128, dropout=0.1,
                prior_bins=prior.logit_now.shape[1])
    base.update(overrides)
    if base.get("trace_taus"):
        base.setdefault("det_start", track.det_start)       # the evidence memory starts as a persistence rule when sightings are explicit
    return ObserverConfig(**base)


def get_observer(track: Track, prior: TimePrior, name: str, cfg: ObserverConfig, tc: TrainConfig, force: bool = False,
                 val_panel: tuple | None = None, init: BeliefObserver | None = None) -> BeliefObserver:
    """Load a stored observer or train it.

    ``val_panel``: schedules the checkpoint is selected on (default: the training panel). ``init``: fine-tune a copy of this
    observer instead of training from a random initialisation; the copy's starting weights stay a candidate checkpoint.
    """
    observer = None if force else load_observer(track, name)
    if observer is None:
        started = time.time()
        extra = {"val_panel": val_panel} if val_panel else {}
        if init is not None:
            start = BeliefObserver(init.cfg).to(track.store.device)
            start.load_state_dict(init.state_dict())
            cfg, extra = init.cfg, {**extra, "init": start, "keep_start": True}
        observer, history = train_observer(track.store, cfg, tc, prior=prior, verbose=False, **extra)
        save_observer(track, name, observer, history)
        best = min(history["history"], key=lambda r: r["val_score"])
        log_event("train_observer", experiment=track.experiment, name=name, parameters=history["parameters"], best_step=best["step"],
                  val_score=best["val_score"], seconds=time.time() - started, config=history["config"], train=history["train"])
        print(f"trained {name}: {history['parameters']} params, best@{best['step']} val {best['val_score']:.5f}, {time.time() - started:.0f}s", flush=True)
        del history
        release_memory()
    return observer


# ---------------------------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------------------------
def stored(track: Track, tag: str) -> bool:
    """A stored evaluation may be reused (resume) unless a re-evaluation was asked for."""
    return RESUME and not REEVAL and (RUNS / track.experiment / f"{tag}.npz").exists()


def run_eval(track: Track, tag: str, observer, policy, budget: int, every: int = 1, meta: dict | None = None, split: str | None = None,
             verbose: bool = True) -> dict:
    started = time.time()
    split = split or EVAL_SPLIT
    if stored(track, tag):
        return load_result(track.experiment, tag)[2]
    result, calibrator = evaluate(observer, policy, track.store, track.table, budget, every=every, split=split)
    info = {"observer": tag.split("__")[1] if "__" in tag else tag, "policy": policy.name, "budget": budget, "every": every, "split": split,
            "privileged_policy": bool(getattr(policy, "privileged", False)),
            "contract_relaxation": "second pick of a step sees the first purchased frame" if getattr(policy, "sequential", False) else None,
            **(meta or {})}
    row = save_result(track.experiment, tag, result, info, calibrator)
    del result
    release_memory()
    if verbose:
        print(f"{tag:58s} now {row['brier_now']:.5f}/{row['logloss_now']:.5f} fut {row['brier_fut']:.5f}/{row['logloss_fut']:.5f} "
              f"paid {row['cost_paid_per_step']:.3f} valid {row['cost_valid_per_step']:.3f} [{time.time() - started:.0f}s]", flush=True)
    return row


def tag_of(seed, observer: str, policy: str, budget: int, every: int = 1) -> str:
    return f"s{seed}__{observer}__{policy}__k{budget}e{every}"


# ---------------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------------
def has_token_layout(track: Track) -> bool:
    """Payloads in the privileged-token layout (label-derived, or the visual adapter read-out) can feed the classical trackers."""
    return track.name in ("priv_full", "ctrl_beacon") or (track.name.startswith("vis_") and not track.name.endswith("_cls"))


# Validation search space of the two classical trackers (see ``stage_classical``). Forgetting times are in decision steps
# (0.75 s to 24 s). Probabilistic visual read-outs get a sighting threshold, and wider ranges for the probability given to a
# fresh sighting (``hit_visual``) and for the weight of negative evidence (``miss_power_visual``): a detection by the perception
# adapter is less reliable than a label, and a frame in which the adapter detects nothing says less than a label that shows nothing.
CLASSICAL_GRID = {"tau": (3.0, 6.0, 12.0, 24.0, 48.0, 96.0), "hit": (0.8, 0.9, 0.97), "hit_visual": (0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97),
                  "miss_power": (0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0), "miss_power_visual": (0.03, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0),
                  "det_gain": (0.1, 0.25, 0.5, 1.0, 2.3, 3.5), "det_threshold_privileged": (0.0,), "det_threshold_visual": (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)}


def stage_classical(track: Track) -> dict:
    """Prior, tuned persistence and tuned transition filter.

    The two classical trackers are tuned on validation SEPARATELY FOR EVERY ACQUISITION SETTING in which they are
    compared (one camera in turn, two cameras in turn, all five), so no comparison uses hyper-parameters chosen for
    a different amount of evidence. They are tuned on the score they are judged by: the Brier score after the
    validation recalibration that every reported number gets (current occupancy plus the one-second forecast).

    Search. The sighting threshold (visual read-outs only) is chosen first, at the default sighting strength; then the
    full grid of the remaining parameters is searched at that threshold: for the persistence rule the probability a
    fresh sighting gets (``hit``) and one forgetting time per head (the two heads are scored independently, so each
    gets its own best time from the same rollouts); for the filter the weight of negative evidence (``miss_power``)
    and the intensity of a sighting (``det_gain``). The threshold is then searched once more at the chosen parameters,
    because the best threshold at the default strength need not be the best one at another. With a single threshold
    (label-derived tokens) the second pass evaluates nothing new. A pick on the edge of its grid is logged as such.
    """
    table, store = track.table, track.store
    prior = TimePrior(table, device=store.device)
    out = {"prior": prior}
    run_eval(track, tag_of("x", "prior", "no_observation", 0), prior, S.NoQuery(), 1)
    if not has_token_layout(track):
        return out
    val = table.episodes_of("val")
    settings = ((S.RoundRobin(skip_dead=True), 1), (S.RoundRobin(skip_dead=True), 2), (S.AllCameras(), 5))
    todo = [(policy, budget) for policy, budget in settings
            if not (stored(track, tag_of("x", "persistence", policy.name, budget)) and stored(track, tag_of("x", "filter", policy.name, budget)))]
    if not todo:
        return out

    from cs2ab.evaluation.metrics import episode_targets
    from cs2ab.evaluation.rollout import fit_calibrator

    def val_scores(observer, policy, budget) -> tuple:
        """Validation Brier after validation recalibration: (current, one second ahead)."""
        run = rollout(observer, policy, store, val, budget, keep_logits=True)
        targets = episode_targets(table, val, device=store.device, max_len=run.logit_now.shape[1])
        calibrator = fit_calibrator(run.logit_now, run.logit_fut, targets, device=store.device)
        ln, lf = calibrator(torch.as_tensor(run.logit_now, device=store.device).float(), torch.as_tensor(run.logit_fut, device=store.device).float())
        m_now, m_fut = targets.m_now[..., None].float(), targets.m_fut[..., None].float()
        now = (((torch.sigmoid(ln) - targets.y_now) ** 2) * m_now).sum() / (m_now.sum() * ln.shape[-1])
        fut = (((torch.sigmoid(lf) - targets.y_fut) ** 2) * m_fut).sum() / (m_fut.sum() * lf.shape[-1])
        return float(now), float(fut)

    thresholds = CLASSICAL_GRID["det_threshold_privileged"] if track.privileged else CLASSICAL_GRID["det_threshold_visual"]
    hits = CLASSICAL_GRID["hit"] if track.privileged else CLASSICAL_GRID["hit_visual"]
    powers = CLASSICAL_GRID["miss_power"] if track.privileged else CLASSICAL_GRID["miss_power_visual"]
    taus, gains = CLASSICAL_GRID["tau"], CLASSICAL_GRID["det_gain"]
    tracker = TransitionFilter(table, device=store.device)                  # its fitted tables do not depend on the tuned parameters

    def edge(value, grid) -> bool:
        return len(grid) > 1 and value in (grid[0], grid[-1])

    for policy, budget in todo:
        def persistence_at(hit: float, threshold: float) -> tuple:
            """Best forgetting time per head at one (hit, threshold): ``(score, tau_now, tau_fut)``."""
            scores = [val_scores(Persistence(prior, tau_now=tau, tau_fut=tau, hit=hit, det_threshold=threshold), policy, budget) for tau in taus]
            i_now, i_fut = int(np.argmin([s[0] for s in scores])), int(np.argmin([s[1] for s in scores]))
            return scores[i_now][0] + scores[i_fut][1], taus[i_now], taus[i_fut]

        def filter_at(power: float, gain: float, threshold: float) -> float:
            tracker.miss_power, tracker.det_gain, tracker.det_threshold = power, gain, threshold
            return sum(val_scores(tracker, policy, budget))

        searched = {(0.9, th): persistence_at(0.9, th) for th in thresholds}
        p_threshold = min(thresholds, key=lambda th: searched[(0.9, th)][0])
        searched.update({(hit, p_threshold): persistence_at(hit, p_threshold) for hit in hits if hit != 0.9})
        p_hit = min(hits, key=lambda hit: searched[(hit, p_threshold)][0])
        searched.update({(p_hit, th): persistence_at(p_hit, th) for th in thresholds if (p_hit, th) not in searched})      # second pass over the threshold
        p_threshold = min(thresholds, key=lambda th: searched[(p_hit, th)][0])
        p_score, tau_now, tau_fut = searched[(p_hit, p_threshold)]

        tried = {(power, 1.0, th): filter_at(power, 1.0, th) for th in thresholds for power in powers}
        f_threshold = min(thresholds, key=lambda th: min(tried[(power, 1.0, th)] for power in powers))
        tried.update({(power, gain, f_threshold): filter_at(power, gain, f_threshold) for power in powers for gain in gains if gain != 1.0})
        f_power, f_gain = min(((power, gain) for power in powers for gain in gains), key=lambda g: tried[(g[0], g[1], f_threshold)])
        tried.update({(f_power, f_gain, th): filter_at(f_power, f_gain, th) for th in thresholds if (f_power, f_gain, th) not in tried})   # second pass
        f_threshold = min(thresholds, key=lambda th: tried[(f_power, f_gain, th)])
        f_score = tried[(f_power, f_gain, f_threshold)]

        setting = f"{policy.name}_k{budget}"
        edges = {"persistence_tau_now": edge(tau_now, taus), "persistence_tau_fut": edge(tau_fut, taus), "persistence_hit": edge(p_hit, hits),
                 "persistence_det_threshold": edge(p_threshold, thresholds), "filter_miss_power": edge(f_power, powers),
                 "filter_det_gain": edge(f_gain, gains), "filter_det_threshold": edge(f_threshold, thresholds)}
        log_event("tune_classical", experiment=track.experiment, setting=setting, criterion="validation Brier after recalibration, now + one second ahead",
                  persistence_tau_now=tau_now, persistence_tau_fut=tau_fut, persistence_hit=p_hit, persistence_det_threshold=p_threshold,
                  persistence_val_score=p_score, filter_miss_power=f_power, filter_det_gain=f_gain, filter_det_threshold=f_threshold,
                  filter_val_score=f_score, pick_on_grid_edge=edges, grid={k: list(v) for k, v in CLASSICAL_GRID.items()}, filter_fit=tracker.fit_summary)
        print(f"{setting}: persistence tau_now {tau_now} tau_fut {tau_fut} hit {p_hit} threshold {p_threshold} (val {p_score:.5f}) | "
              f"filter miss_power {f_power} det_gain {f_gain} threshold {f_threshold} (val {f_score:.5f}) | on a grid edge: "
              f"{[name for name, on_edge in edges.items() if on_edge] or 'none'}", flush=True)
        persistence = Persistence(prior, tau_now=tau_now, tau_fut=tau_fut, hit=p_hit, det_threshold=p_threshold)
        run_eval(track, tag_of("x", "persistence", policy.name, budget), persistence, policy, budget,
                 meta={"tuned_on": f"validation, {setting}", "tau_now": tau_now, "tau_fut": tau_fut, "hit": p_hit, "det_threshold": p_threshold,
                       "pick_on_grid_edge": json.dumps({k: v for k, v in edges.items() if k.startswith("persistence")})})
        tracker.miss_power, tracker.det_gain, tracker.det_threshold = f_power, f_gain, f_threshold
        run_eval(track, tag_of("x", "filter", policy.name, budget), tracker, policy, budget,
                 meta={"tuned_on": f"validation, {setting}", "miss_power": f_power, "det_gain": f_gain, "det_threshold": f_threshold,
                       "pick_on_grid_edge": json.dumps({k: v for k, v in edges.items() if k.startswith("filter")})})
    return out


def fixed_policies(track: Track, budget: int) -> list:
    """Non-learned deployable policies and hindsight diagnostics at a given per-step budget."""
    if budget == 5:
        return [S.AllCameras()]
    policies = [S.RandomCamera(seed=11), S.RandomCamera(seed=11, skip_dead=True), S.RoundRobin(), S.RoundRobin(skip_dead=True),
                S.SalienceLastFrame(track.detect_fn), Clairvoyant(), VisibilityOracle(track.table)]
    if budget == 1:
        policies = [S.FixedCamera(), S.FixedCamera(switch_on_death=True)] + policies
    return policies


def stage_policies(track: Track, observer, seed: int, name: str = "evgru", budgets=(1, 2, 5), rates=(2, 4, 8, 16, 32)) -> None:
    run_eval(track, tag_of(seed, name, "no_observation", 0), observer, S.NoQuery(), 1)
    for budget in budgets:
        for policy in fixed_policies(track, budget):
            run_eval(track, tag_of(seed, name, policy.name, budget), observer, policy, budget)
    for every in rates:
        run_eval(track, tag_of(seed, name, "round_robin_alive", 1, every), observer, S.RoundRobin(skip_dead=True), 1, every=every)
    for every in (5, 20):
        run_eval(track, tag_of(seed, name, "all_five", 5, every), observer, S.AllCameras(), 5, every=every)


# gain_*: counterfactual-gain selector (slot scorer; "_mlp": the flat scorer of the first design; "_nomem": query bookkeeping only)
SELECTORS = ("gain_h8", "gain_h1", "gain_h8_nomem", "gain_h8_mlp", "mvselect_stale", "mvselect_seq", "sharma_reacquire", "sharma_belief", "sight_new",
             "sight_any")


def selector_path(track: Track, seed: int, name: str, kind: str, budget: int) -> Path:
    return model_dir(track) / f"s{seed}__{name}__{kind}__k{budget}.pt"


def build_selector(observer, kind: str, budget: int, weights: dict, device):
    """Rebuild a trained selector policy from stored weights."""
    if kind.startswith("gain"):
        use_memory = "nomem" not in kind
        if "s.0.weight" in weights:                                 # slot scorer
            features = SlotFeatures(observer, use_memory=use_memory)
            scorer = SlotScorer(features.global_dim, features.slot_dim, budget, hidden=weights["s.0.weight"].shape[0]).to(device)
        else:                                                       # flat scorer (first design)
            features = memory_features if use_memory else bookkeeping_features
            in_dim = BOOK_DIM + (observer.memory_dim if use_memory else 0)
            scorer = Scorer(in_dim, weights["net.6.weight"].shape[0], hidden=weights["net.1.weight"].shape[0]).to(device)
        scorer.load_state_dict(weights)
        return ScoredPolicy(scorer.eval(), features, budget, name=kind)
    if kind.startswith("sight"):
        scorer = Scorer(BOOK_DIM + observer.memory_dim, weights["net.6.weight"].shape[0], hidden=weights["net.1.weight"].shape[0]).to(device)
        scorer.load_state_dict(weights)
        return PerCameraPolicy(scorer.eval(), memory_features, budget, name=kind)
    if kind.startswith("mvselect"):
        glance = GlanceState(observer)
        net = MVSelectNet(observer.cfg.slot_dim).to(device)
        net.load_state_dict(weights)
        sequential = kind == "mvselect_seq"
        return QPolicy(net.eval(), glance if sequential else _StaleState(glance), budget, kind, sequential=sequential)
    net = SchedulerNet(SchedulerState.dim).to(device)
    net.load_state_dict(weights)
    return QPolicy(net.eval(), SchedulerState(), budget, kind)


def load_selector(track: Track, observer, seed: int, name: str, kind: str, budget: int):
    path = selector_path(track, seed, name, kind, budget)
    if not path.exists():
        return None
    blob = torch.load(path, map_location=track.store.device, weights_only=False)
    return build_selector(observer, kind, budget, blob["weights"], track.store.device)


def stage_selectors(track: Track, observer, seed: int, name: str = "evgru", budgets=(1, 2), which=SELECTORS,
                    rounds: int = 3, quick: bool = False) -> dict:
    """Train the learned selectors against one frozen observer and evaluate them on the test split."""
    table, store = track.table, track.store
    learned = {}
    for budget in budgets:
        base = S.RoundRobin(skip_dead=True)
        for kind in which:
            if kind == "mvselect_seq" and budget < 2:
                continue                                   # the within-step port needs a first frame to condition on
            started = time.time()
            policy = load_selector(track, observer, seed, name, kind, budget) if RESUME else None
            log = None
            if policy is None:
                if kind.startswith("gain"):
                    horizon = int(kind.split("_h")[1].split("_")[0])
                    cfg = SelectorConfig(budget=budget, horizon=horizon, rounds=1 if quick else rounds, use_memory="nomem" not in kind,
                                         scorer="mlp" if kind.endswith("_mlp") else "slot", seed=seed)
                    policy, log = train_gain_selector(observer, store, table, cfg, base, name=kind, verbose=False)
                    weights = policy.scorer.state_dict()
                elif kind.startswith("sight"):
                    cfg = SightConfig(budget=budget, rounds=1 if quick else rounds, novel_below=0.5 if kind == "sight_new" else None, seed=seed)
                    policy, log = train_sight_selector(observer, store, table, cfg, base, name=kind, verbose=False)
                    weights = policy.scorer.state_dict()
                else:
                    cfg = QTrainConfig(kind=kind, budget=budget, rounds=2 if quick else rounds + 2, steps_per_round=100 if quick else 600, seed=seed)
                    policy, log = train_q_selector(observer, store, table, cfg, verbose=False)
                    weights = policy.net.state_dict()
                torch.save({"weights": weights, "kind": kind, "budget": budget, "log": log}, selector_path(track, seed, name, kind, budget))
                log_event("train_selector", experiment=track.experiment, seed=seed, observer=name, selector=kind, budget=budget, log=log,
                          seconds=time.time() - started)
                print(f"trained selector {kind} k{budget} in {time.time() - started:.0f}s: "
                      + " | ".join(f"r{r['round']} val {r['val_brier_now']:.5f}" for r in log), flush=True)
                release_memory()
            learned[(kind, budget)] = policy
            run_eval(track, tag_of(seed, name, kind, budget), observer, policy, budget,
                     meta={"selector_log": json.dumps(log), "train_seconds": time.time() - started})
    return learned


def stage_sparse(track: Track, observer, policies: dict, seed: int, name: str = "evgru", rates=(2, 4, 8)) -> None:
    """Fixed lower query rates: one decision every ``every`` steps. Does choosing well matter more when looking is rare?

    Only policies that are defined for thinned rates take part: heuristics, and selectors whose training histories
    include thinned acquisition (the gain selector and the sighting forecaster). The adapted Q-selectors are trained
    and defined for one decision per step; they are skipped here, and the skip is logged.
    """
    skipped = sorted(label for label, (policy, _) in policies.items() if not getattr(policy, "supports_sparse", True))
    if skipped:
        log_event("sparse_skipped", experiment=track.experiment, seed=seed, observer=name, policies=skipped,
                  reason="trained and defined for one decision per step only")
        print(f"sparse stage: skipped {skipped} (defined for one decision per step only)", flush=True)
    for every in rates:
        for label, (policy, budget) in policies.items():
            if label in skipped:
                continue
            run_eval(track, tag_of(seed, name, label, budget, every), observer, policy, budget, every=every)


def stage_validation(track: Track, observer, seed: int, policies: list, name: str = "evgru") -> dict:
    """Raw (uncalibrated) VALIDATION scores of deployable policies.

    These are the only numbers used to pick a reference policy or a "strongest baseline" for a test comparison, so
    no such choice is made on test scores. ``policies``: ``[(label, policy, budget)]``.
    """
    path = ensure(RUNS / track.experiment / "validation") / f"s{seed}__{name}.json"
    scores = json.loads(path.read_text()) if (RESUME and path.exists()) else {}       # entries of other budgets are kept
    val = track.table.episodes_of("val")
    for label, policy, budget in policies:
        key = f"{label}__k{budget}"
        if (key in scores and not REEVAL) or getattr(policy, "privileged", False):
            continue
        m = rollout(observer, policy, track.store, val, budget).metrics()
        scores[key] = {"policy": label, "budget": budget, "brier_now": m["brier_now"], "logloss_now": m["logloss_now"], "brier_fut": m["brier_fut"],
                       "logloss_fut": m["logloss_fut"], "valid_per_step": m["cost_valid_per_step"]}
        print(f"validation {key:36s} brier now {m['brier_now']:.5f} fut {m['brier_fut']:.5f}", flush=True)
    path.write_text(json.dumps(scores, indent=1))
    log_event("validation_scores", experiment=track.experiment, seed=seed, observer=name, scores=scores)
    return scores


def stage_adaptive(track: Track, observer, policy: ScoredPolicy, seed: int, name: str = "evgru",
                   rates=(0.5, 0.25, 0.125, 0.0625, 0.03125)) -> None:
    """Adaptive-rate frontier: query only when the predicted gain exceeds a threshold.

    For every target rate the threshold is found by bisection on VALIDATION rollouts so that the realised share of
    decision steps with a query matches the target (the realised rate is not a simple quantile of the always-query
    scores, because skipping a query changes the memory the next score is computed from).
    """
    table, store = track.table, track.store
    val_eps = table.episodes_of("val")

    class Recorder:
        def __init__(self):
            self.values = []

        def before_query(self, ctx, env, obs, state, tracker, side, targets):
            if ctx.t < targets.m_now.shape[1]:
                # Where fewer cameras than the budget are not known to be dead, the best score carries the dead-camera penalty
                # instead of a predicted gain; such steps must not set the range the thresholds are searched in.
                keep = targets.m_now[:, ctx.t] & ((~ctx.dead).sum(1) >= policy.k)
                self.values.append(policy.scores(ctx).max(1).values[keep].cpu())

        def after_step(self, *args):
            pass

    recorder = Recorder()
    rollout(observer, policy, store, val_eps, policy.k, collector=recorder)
    values = torch.cat(recorder.values).numpy()
    lo_all, hi_all = float(values.min()), float(values.max())

    def gated(threshold: float, label: str = "probe") -> ScoredPolicy:
        return ScoredPolicy(policy.scorer, policy.features, policy.k, name=label, threshold=threshold)

    def realised(threshold: float) -> float:
        return rollout(observer, gated(threshold), store, val_eps, policy.k).cost["paid_per_step"] / policy.k

    for rate in rates:
        tag = tag_of(seed, name, f"{policy.name}_rate{int(round(rate * 1000)):04d}", policy.k)
        if stored(track, tag):
            continue
        lo, hi = lo_all - 1e-6, hi_all + 1e-6                 # realised(lo) is about 1, realised(hi) is about 0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if realised(mid) > rate:
                lo = mid
            else:
                hi = mid
        threshold = 0.5 * (lo + hi)
        run_eval(track, tag, observer, gated(threshold, f"{policy.name}_rate{int(round(rate * 1000)):04d}"), policy.k,
                 meta={"threshold": threshold, "target_rate": rate, "validation_rate": realised(threshold)})


# ---------------------------------------------------------------------------------------------
# Evidence removal, joint fine-tuning, slot-relabelling check
# ---------------------------------------------------------------------------------------------
def stage_removal(track: Track, observer, policies: dict, seed: int, name: str = "evgru", resets=(8, 32)) -> None:
    """Matched evidence removal on the fixed acquisition trace of each policy (test split).

    ``policies``: ``{label: (policy, budget)}``; only deployable policies are accepted. The calibrator is fitted on
    validation with the intact trace and shared by every condition, so conditions differ in delivered evidence only.
    """
    from types import SimpleNamespace

    from cs2ab.evaluation import removal as R
    from cs2ab.evaluation.metrics import episode_targets
    from cs2ab.evaluation.rollout import fit_calibrator

    table, store = track.table, track.store
    test_eps, val_eps = table.episodes_of(EVAL_SPLIT), table.episodes_of("val")
    out_dir = ensure(RUNS / track.experiment / "removal")
    for label, (policy, budget) in policies.items():
        if getattr(policy, "privileged", False):
            raise ValueError("evidence removal is defined for deployable policies")
        started = time.time()
        val = rollout(observer, policy, store, val_eps, budget, keep_logits=True)
        calibrator = fit_calibrator(val.logit_now, val.logit_fut, episode_targets(table, val_eps, device=store.device, max_len=val.logit_now.shape[1]),
                                    device=store.device)
        base = rollout(observer, policy, store, test_eps, budget, keep_trace=True)
        trace = base.trace != 0
        conditions = R.run_removal(observer, store, table, test_eps, trace, calibrator=calibrator, seed=seed, resets=resets)
        arrays = {"trace": trace, "age_edges": R.AGE_EDGES, "episodes": test_eps}
        for condition, value in conditions.items():
            tag = tag_of(seed, name, f"{label}+{condition}", budget)
            fake = SimpleNamespace(sums=value["sums"], sums_raw=value["sums_raw"], cost=base.cost)
            row = save_result(track.experiment, tag, fake, {"observer": name, "policy": label, "condition": condition, "budget": budget, "every": 1, "split": EVAL_SPLIT,
                                                             "removed_frames": value["removed"], "evidence_removal": True}, calibrator)
            arrays[f"{condition}__ret_sum"], arrays[f"{condition}__ret_count"] = value["retention"]["sum"], value["retention"]["count"]
            print(f"{tag:66s} now {row['brier_now']:.5f}/{row['logloss_now']:.5f} fut {row['brier_fut']:.5f} removed {value['removed']}", flush=True)
        np.savez_compressed(out_dir / f"s{seed}__{name}__{label}__k{budget}.npz", **arrays)
        print(f"removal {label} k{budget}: {time.time() - started:.0f}s", flush=True)


def stage_joint(track: Track, observer, policy, budget: int, seed: int, prior: TimePrior, name: str = "evgru", steps: int = 1500,
                selector_kind: str = "gain_h8", rounds: int = 1) -> tuple:
    """Joint adaptation: fine-tune the observer on the selector's own acquisition traces, then refit the selector.

    Component-wise comparisons hold one part fixed; this stage lets both move. The fine-tuned observer and the refitted
    selector are always saved and evaluated under their own names (``<observer>_joint``); the closed-loop validation
    scores before and after are logged, and whether the joint system is an improvement is read from those.
    """
    table, store = track.table, track.store
    train_eps, val_eps = table.episodes_of("train"), table.episodes_of("val")

    def closed_loop(obs, pol) -> float:
        m = rollout(obs, pol, store, val_eps, budget).metrics()
        return m["logloss_now"] + m["logloss_fut"]

    before = closed_loop(observer, policy)
    from cs2ab.models.selector import EpsilonGreedy

    rec = rollout(observer, EpsilonGreedy(policy, 0.1, seed=seed), store, train_eps, budget, keep_trace=True)
    traces = {"episodes": train_eps, "schedule": rec.trace != 0}
    tuned = BeliefObserver(observer.cfg).to(store.device)
    tuned.load_state_dict(observer.state_dict())
    tc = TrainConfig(steps=steps, eval_every=steps, seed=seed, lr=5e-4, warmup=50)
    tuned, history = train_observer(store, observer.cfg, tc, init=tuned, traces=traces, verbose=False)
    after_fixed_policy = closed_loop(tuned, policy)
    horizon = int(selector_kind.split("_h")[1].split("_")[0])
    new_policy, log = train_gain_selector(tuned, store, table, SelectorConfig(budget=budget, horizon=horizon, rounds=rounds, seed=seed + 7),
                                          policy, name=f"{selector_kind}_joint", verbose=False)
    after_joint = closed_loop(tuned, new_policy)
    save_observer(track, f"s{seed}__{name}_joint_k{budget}", tuned, history)
    log_event("joint_finetune", experiment=track.experiment, seed=seed, budget=budget, val_before=before, val_observer_tuned=after_fixed_policy,
              val_joint=after_joint, selector_log=log)
    print(f"joint k{budget}: val logloss(now+fut) before {before:.5f} | observer tuned {after_fixed_policy:.5f} | selector refit {after_joint:.5f}", flush=True)
    run_eval(track, tag_of(seed, f"{name}_joint", selector_kind, budget), tuned, policy, budget, meta={"joint": "observer_tuned"})
    run_eval(track, tag_of(seed, f"{name}_joint", f"{selector_kind}_joint", budget), tuned, new_policy, budget, meta={"joint": "both"})
    run_eval(track, tag_of(seed, f"{name}_joint", "round_robin_alive", budget), tuned, S.RoundRobin(skip_dead=True), budget, meta={"joint": "observer_tuned"})
    return tuned, new_policy


def stage_permutation(track: Track, observer, policies: dict, seed: int, name: str = "evgru", perm_seeds=(101, 202)) -> None:
    """Camera slots are anonymous: scores under random slot re-labellings must match the unpermuted run up to noise."""
    for label, (policy, budget) in policies.items():
        for perm in perm_seeds:
            tag = tag_of(seed, name, f"{label}+perm{perm}", budget)
            if stored(track, tag):
                continue
            result, calibrator = evaluate(observer, policy, track.store, track.table, budget, permute_seed=perm, split=EVAL_SPLIT)
            row = save_result(track.experiment, tag, result, {"observer": name, "policy": label, "budget": budget, "every": 1, "split": EVAL_SPLIT,
                                                              "slot_permutation_seed": perm}, calibrator)
            print(f"{tag:66s} now {row['brier_now']:.5f}/{row['logloss_now']:.5f} fut {row['brier_fut']:.5f}", flush=True)
