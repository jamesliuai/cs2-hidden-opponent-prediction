"""The report's cost section: what one decision costs when the pipeline starts from the original video.

Source: ``reports/results/cost_profile_<track>_<map>.json`` written by ``scripts/profile_cost.py`` (one held-out round,
decoded from the 1280 x 720 recordings, one decision at a time on this machine's GPU).
"""

from __future__ import annotations

import report_charts as C
import report_doc as D
from report_sections import pct

STEPS_PER_SECOND = 4
POLICIES = (("round_robin_alive_k1", "Rotation, one frame per step", "blue"), ("gain_h8_k1", "Gain selector, one frame per step", "aqua"),
            ("round_robin_alive_k2", "Rotation, two frames per step", "blue"), ("gain_h8_k2", "Gain selector, two frames per step", "aqua"),
            ("all_five_k5", "All five feeds", "orange"))


def ms(value, digits: int = 2) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def small(value: float) -> str:
    """A small positive number with two significant digits, without an exponent sign in the text."""
    if value is None:
        return ""
    if value == 0:
        return "0"
    if value >= 0.001:
        return f"{value:.4f}".rstrip("0").rstrip(".") if value < 0.1 else f"{value:.2f}"
    exponent = 0
    mantissa = value
    while mantissa < 1:
        mantissa *= 10
        exponent += 1
    return f"{mantissa:.1f} × 10⁻" + str(exponent).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))


def section(doc: D.Doc, data, track: str = "vis_dino672_full", map_name: str = "de_dust2") -> bool:
    cost = data.result(f"cost_profile_{track}_{map_name}.json")
    if not cost:
        return False
    decode, comp, closed = cost["decode"], cost["components"], cost["closed_loop"]
    agree = cost["agreement_with_cached_features"]
    doc.h2("What a decision costs on raw video", "cost")
    width, height = decode["resolution"]
    doc.p(f"The experiments above ran on cached features. To price the pipeline as it would run, one held-out round of a `{cost['map']}` test match was decoded from the "
          f"original recordings ({decode['clips']} clips, {width} × {height}, {decode['codec']}, {decode['megabits_per_second']:.1f} Mbit/s per clip) and both observing teams "
          f"were run one decision at a time: decode, resize to 448 × 252, JPEG, frozen encoder ({cost['encoder_parameters_m']:.1f} M parameters), adapter "
          f"({cost['adapter_parameters']:,}), observer ({cost['observer_parameters']:,}), selector. Times are wall-clock with the GPU synchronised, on the {cost['gpu']}.")

    bars = [(label, closed[name]["total_mean_ms"], None, None) for name, label, _ in POLICIES if name in closed]
    rows = []
    for name, label, _ in POLICIES:
        e = closed.get(name)
        if not e:
            continue
        per_second = STEPS_PER_SECOND * e["total_mean_ms"]
        rows.append([label, f"{STEPS_PER_SECOND * e['paid_per_decision']:.1f}", f"{STEPS_PER_SECOND * e['encoder_calls_per_decision']:.1f}", ms(e["select_mean_ms"]),
                     ms(e["encode_mean_ms"]), ms(e["observe_mean_ms"]), ms(e["total_mean_ms"]), ms(e["total_p90_ms"]), f"{per_second:.0f}", pct(per_second / 1000.0, 1, False),
                     f"{e['peak_model_memory_mb']:.0f}"])
    first = next((closed[name] for name, _, _ in POLICIES if name in closed), None)
    if bars:
        svg = C.bar_panels([{"title": "GPU time per decision, from purchased frames to updated belief", "subtitle": "milliseconds, mean over the decisions of one round",
                             "bars": bars, "role": "blue"}], aria="Mean GPU-synchronised time per decision for each acquisition policy, raw-video pipeline",
                           unit="raw", digits=1)
        doc.figure("Time per decision by acquisition policy",
                   f"Closed loop from decoded frames on one held-out round ({first['decisions']:,} decisions per policy). "
                   "Decoding is not included; it is listed in the next table.", svg=svg, png="cost_per_decision",
                   table=(["Policy", "Frames/s bought", "Encoder calls/s", "Select ms", "Encode ms", "Observe ms", "Total ms per decision", "p90", "GPU ms per second of play",
                           "Share of real time", "Peak model memory, MB"], rows))
    one = closed.get("round_robin_alive_k1")
    five = closed.get("all_five_k5")
    if one and five:
        doc.p(f"One frame per step costs {one['total_mean_ms']:.1f} ms of GPU time per decision and all five feeds {five['total_mean_ms']:.1f} ms: "
              f"{five['total_mean_ms'] / one['total_mean_ms']:.1f} times as much for {five['encoder_calls_per_decision'] / max(one['encoder_calls_per_decision'], 1e-9):.1f} times the "
              "encoder calls, because the observer step and the fixed overhead of a forward pass do not shrink with the number of frames. At four decisions per second both run "
              f"far inside real time on this GPU ({pct(STEPS_PER_SECOND * one['total_mean_ms'] / 1000, 1, False)} and {pct(STEPS_PER_SECOND * five['total_mean_ms'] / 1000, 1, False)} "
              "of it), so on one desktop GPU the saving is a saving in throughput per GPU, not a condition for running at all.")

    rows = [["Video decode, per source frame (one CPU thread)", ms(decode["ms_per_source_frame_one_thread"]), "32 source frames per second and stream"],
            ["Video decode, one stream in real time", pct(decode["one_stream_realtime_cpu_share"], 0, False) + " of a core", "five streams run in parallel on five cores"],
            ["Resize to 448 × 252, per kept frame", ms(decode["resize_ms_per_kept_frame"]), "CPU"],
            ["JPEG round trip, per kept frame", ms(decode["jpeg_roundtrip_ms_per_kept_frame"]), "CPU; mirrors the stored frames"]]
    for b in (1, 2, 5):
        e, only = comp.get(f"encoder_adapter_batch{b}"), comp.get(f"encoder_only_batch{b}")
        if e:
            rows.append([f"Encoder and adapter, {b} frame{'s' if b > 1 else ''}", ms(e["median_ms"]), f"encoder alone {ms(only['median_ms'])} ms" if only else ""])
    if "observer_step" in comp:
        rows.append(["Observer step", ms(comp["observer_step"]["median_ms"]), "one decision, batch of one episode"])
    for name, label, _ in POLICIES:
        e = comp.get(f"select_{name}")
        if e and name.startswith("gain"):
            rows.append([f"Selector score ({label.lower()})", ms(e["median_ms"]), ""])
    if "upload_one_frame" in comp:
        rows.append(["Frame upload to the GPU", ms(comp["upload_one_frame"]["median_ms"]), ""])
    doc.table(["Component", "Median ms", "Note"], rows, align="lrl",
              caption="Component costs on this machine. Decode times are per frame of the original video; the grid keeps every eighth frame.")
    doc.p(f"**What selection does not save.** The recordings have a key frame every {decode['mean_frames_between_keyframes']:.0f} frames on average, so a frame of a stream "
          "that was not being decoded cannot be fetched without decoding back to the last key frame. A system that may ask for any camera at the next step has to keep all "
          f"five decoders running ({pct(5 * decode['one_stream_realtime_cpu_share'], 0, False)} of one core in total on this machine) or accept that delay. The cost axis of "
          "this report counts frames given to the encoder; decoding is a separate, roughly constant cost that the choice of camera does not reduce.")
    beliefs = agree.get("beliefs") or {}
    fixed = [b for name, b in beliefs.items() if not name.startswith("gain")]
    learned = [b for name, b in beliefs.items() if name.startswith("gain")]
    text = (f"**Agreement with the cached features.** The evidence tokens computed from the decoded video differ from the cached ones by {small(agree['token_max_abs_diff_mean'])} "
            f"on average in their largest component (99th percentile {small(agree['token_max_abs_diff_p99'])}, maximum {small(agree['token_max_abs_diff_max'])}; "
            f"{agree['frames_compared']:,} frames), which is the size of the cache's 16-bit rounding.")
    if fixed:
        text += (f" On the fixed schedules both pipelines buy the same frames, and their beliefs differ by {small(max(b['logit_abs_diff_mean'] for b in fixed))} in log-odds on "
                 f"average and by at most {small(max(b['logit_abs_diff_max'] for b in fixed))}.")
    if learned:
        same = min(b["same_choice_share"] for b in learned)
        text += (f" The gain selector made the same choice at {pct(same, 2, False)} of its decisions. After a different choice the two runs are shown different frames, "
                 f"so their beliefs can part: the largest difference was {max(b['logit_abs_diff_max'] for b in learned):.2f} in log-odds, the 99th percentile "
                 f"{small(max(b['logit_abs_diff_p99'] for b in learned))}.")
    doc.p(text)
    return True
