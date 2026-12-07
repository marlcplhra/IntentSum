"""Conservative, auditable whole-row filtering AFTER full-screen OCR matching."""
import hashlib
from copy import deepcopy
from pathlib import Path

from page_diff import Settings, configuration as page_configuration
from page_diff import compress_trajectory as render_pages

import math
import os
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from statistics import median

from page_diff import PREFIX, REGIONS, group_lines, quote


@dataclass(frozen=True)
class FontSettings:
    mode: str = "over_budget"
    alpha: float = 0.7
    min_reference_lines: int = 3

    def __post_init__(self):
        if self.mode not in {"off", "over_budget", "all"}:
            raise ValueError("INTENTSUM_FONT_MODE must be off, over_budget, or all")
        if not math.isfinite(self.alpha) or not 0 < self.alpha <= 1:
            raise ValueError("INTENTSUM_FONT_ALPHA must be in (0, 1]")
        if self.min_reference_lines < 3:
            raise ValueError("min_reference_lines must be at least 3")

    @classmethod
    def from_env(cls):
        return cls(
            mode=os.environ.get("INTENTSUM_FONT_MODE", "over_budget"),
            alpha=float(os.environ.get("INTENTSUM_FONT_ALPHA", ".7")),
        )


def cell_height(cell):
    # Original quadrilateral side height / screenshot height, supplied by the
    # loader. Missing/ambiguous geometry is retained rather than guessed.
    value = getattr(cell, "line_height", 0.0)
    return value if math.isfinite(value) and value > 0 else None


def row_neighbors(first, second):
    """Different-size text can share a baseline without sharing a center."""
    a, b = first["bbox"], second["bbox"]
    ha, hb = a[3] - a[1], b[3] - b[1]
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    # Only horizontally separated boxes: do not join overlapping paragraphs.
    separate = a[2] <= b[0] or b[2] <= a[0]
    return separate and min(ha, hb) > 0 and overlap >= 0.8 * min(ha, hb)


def filter_rows(result, observations, token_count, settings, font, token_budget):
    """Mutate rendered metadata only; raw cells, matches and targets stay intact."""
    before_tokens = result["stats"]["input_tokens"]
    enabled = font.mode == "all" or (
        font.mode == "over_budget"
        and token_budget is not None
        and before_tokens > token_budget
    )
    targets = defaultdict(set)
    links = defaultdict(list)
    for event in result["selected_events"]:
        targets[event["before"]].update(event["target"]["cell_ids"])
        for match in event["matches"]:
            first = (event["before"], match["before_cell"])
            second = (event["after"], match["after_cell"])
            links[first].append(second)
            links[second].append(first)
    actual_targets = {obs_id: set(ids) for obs_id, ids in targets.items()}
    # A target shown once and reused on later same-page screens must remain
    # visible in that earlier occurrence too. Only raw observable matches link it.
    pending = deque(
        (obs_id, cell_id) for obs_id, ids in targets.items() for cell_id in ids
    )
    seen = set(pending)
    while pending:
        node = pending.popleft()
        for other in links[node]:
            if other not in seen:
                seen.add(other)
                targets[other[0]].add(other[1])
                pending.append(other)
    screens = {}
    for obs in observations:
        rows = group_lines(obs.cells, settings)
        cells = {c.id: c for c in obs.cells}
        heights = []
        for row in rows:
            values = [cell_height(cells[i]) for i in row["cell_ids"]]
            h = max(values) if values and all(v is not None for v in values) else None
            heights.append(h)
        # Keypad digits/symbols and status-bar OCR must not inflate body font.
        reference = [
            h
            for row, h in zip(rows, heights)
            if h
            and row["bbox"][1] >= settings.status_bar_height
            and any(c.isalpha() for c in row["text"])
            and all(len(str(cells[i].text).splitlines()) == 1 for i in row["cell_ids"])
        ]
        baseline = (
            median(reference) if len(reference) >= font.min_reference_lines else None
        )
        screens[obs.id] = dict(
            rows=rows,
            heights=heights,
            baseline=baseline,
            reference_lines=len(reference),
            cells=cells,
        )
    sections = result["input_prompt"][len(PREFIX) + 2 :].split("\n\n")
    blocks = [
        (
            0,
            min(observations, key=lambda o: o.order).id,
            result["initial_regions"],
            True,
        )
    ]
    blocks.extend(
        (e["index"], e["after"], e["regions"], e["page_kind"] == "new")
        for e in result["selected_events"]
        if e["regions"]
    )
    audit, shown = [], defaultdict(set)
    for index, obs_id, regions, full in blocks:
        screen = screens[obs_id]
        rows, heights, baseline, cells = (
            screen[k] for k in ("rows", "heights", "baseline", "cells")
        )
        candidate_count = sum(map(len, regions.values()))
        header = sections[index].split("\n", 1)[0]
        output = [header]
        for name in REGIONS:
            if name not in regions:
                continue
            candidates = regions[name]
            retained = []
            for line in candidates:
                ids = set(line["cell_ids"])
                members = [
                    j for j, row in enumerate(rows) if ids.intersection(row["cell_ids"])
                ]
                # Include a large unchanged neighbor even when only a small
                # fragment of this physical row survived the screen diff.
                neighbors = set(members)
                for j, row in enumerate(rows):
                    if any(row_neighbors(row, rows[k]) for k in members):
                        neighbors.add(j)
                whole_ids = {i for j in neighbors for i in rows[j]["cell_ids"]}
                values = [heights[j] for j in neighbors]
                h = (
                    max(values)
                    if values and all(v is not None for v in values)
                    else None
                )
                reasons = []
                if whole_ids & targets[obs_id]:
                    reasons.append("action_target_row")
                # Preserve nearby field labels/units accompanying a target.
                for row in rows:
                    if not targets[obs_id].intersection(row["cell_ids"]):
                        continue
                    a, b = line["bbox"], row["bbox"]
                    gap = max(0.0, a[1] - b[3], b[1] - a[3])
                    if min(a[2], b[2]) > max(a[0], b[0]) and gap <= max(
                        b[3] - b[1], baseline or 0.0
                    ):
                        reasons.append("action_target_neighbor")
                        break
                if any(len(str(cells[i].text).splitlines()) > 1 for i in whole_ids):
                    reasons.append("multiline_geometry")
                # OCR sometimes measures two lines of one short title at
                # different heights. Keep its close, aligned continuation intact.
                a = line["bbox"]
                for j, row in enumerate(rows):
                    b = row["bbox"]
                    other_h = heights[j]
                    gap = max(a[1] - b[3], b[1] - a[3])
                    if (
                        j not in neighbors
                        and h
                        and other_h
                        and baseline
                        and len(line["text"]) <= 80
                        and len(row["text"]) <= 80
                        and 0 <= gap <= 0.6 * max(h, other_h)
                        and abs(a[0] - b[0]) <= settings.position_tolerance
                        and 0.5 <= h / other_h <= 2.0
                        and other_h >= font.alpha * baseline
                    ):
                        reasons.append("short_text_block")
                        break
                if not full and candidate_count <= 3:
                    reasons.append("short_screen_update")
                if (
                    not full
                    and len(line["text"]) <= 80
                    and any(c.isdigit() for c in line["text"])
                ):
                    reasons.append("changed_numeric_value")
                body = [
                    j
                    for j, row in enumerate(rows)
                    if row["bbox"][1] >= settings.status_bar_height
                ]
                if any(j in body[:2] and len(rows[j]["text"]) <= 120 for j in members):
                    reasons.append("page_heading")
                if h is None:
                    reasons.append("missing_height")
                if baseline is None:
                    reasons.append("insufficient_reference")
                drop = bool(enabled and not reasons and h < font.alpha * baseline)
                audit.append(
                    dict(
                        section=index,
                        observation_id=obs_id,
                        region=name,
                        text=line["text"],
                        cell_ids=line["cell_ids"],
                        whole_row_cell_ids=sorted(whole_ids),
                        line_height=h,
                        screen_reference_height=baseline,
                        height_ratio=h / baseline if h and baseline else None,
                        decision="drop" if drop else "keep",
                        protected_reasons=reasons,
                        reason="small_whole_row"
                        if drop
                        else "filter_inactive"
                        if not enabled
                        else "protected"
                        if reasons
                        else "height_above_threshold",
                    )
                )
                if not drop:
                    retained.append(line)
                    shown[obs_id].update(ids)
            regions[name] = retained
            output.append(name + ":")
            output.extend(quote(line["text"]) for line in retained)
            if not retained:
                output.append(
                    "SMALL_TEXT_OMITTED (small text filtered)" if candidates else "NONE"
                )
        sections[index] = "\n".join(output)
    for obs_id, ids in actual_targets.items():
        shown[obs_id].update(ids)
    prompt = PREFIX + "\n\n" + "\n\n".join(sections)
    result["input_prompt"] = prompt
    result["selected_pages"] = [
        dict(id=o.id, source_step=o.source_step, cell_ids=sorted(shown[o.id]))
        for o in sorted(observations, key=lambda o: o.order)
        if shown[o.id]
    ]
    dropped = sum(row["decision"] == "drop" for row in audit)
    result["font_filter"] = dict(
        **asdict(font),
        enabled=enabled,
        token_budget=token_budget,
        height_measure="normalized_original_polygon_side_height",
        row_measure="maximum_member_height_in_full_screen_row",
        screen_references={
            k: dict(height=v["baseline"], reference_lines=v["reference_lines"])
            for k, v in screens.items()
        },
        rows=audit
    )
    result["stats"].update(
        input_tokens_before_font_filter=before_tokens,
        input_tokens=token_count(prompt),
        font_filtered_lines=dropped,
        font_filtered_facts=dropped,
        font_filter_enabled=enabled,
        font_filter_token_budget=token_budget,
        selected_observations=len(result["selected_pages"]),
    )
    return result


VERSION = "font_filter"
TRUNCATION_POLICY = "preserve_prefix_keep_tail"


def configuration():
    result = page_configuration()
    digest = hashlib.sha256(result["implementation_sha256"].encode())
    for name in ("font_filter.py", "tokenization.py"):
        digest.update(name.encode())
        digest.update((Path(__file__).parent / name).read_bytes())
    result.update(
        version=VERSION,
        implementation_sha256=digest.hexdigest(),
        truncation_policy=TRUNCATION_POLICY,
        protected_prefix=PREFIX,
        newline_encoding="added_token",
        newline_token="\n",
        newline_embedding_initialization="copy_sentencepiece_space",
        font_filter=asdict(FontSettings.from_env()),
        font_filter_unit="whole_row_after_screen_diff",
    )
    return result


def compress_trajectory(
    observations,
    actions,
    token_count,
    settings=None,
    font_settings=None,
    token_budget=None,
):
    settings = settings or Settings.from_env()
    result = render_pages(observations, actions, token_count, settings)
    result["version"] = VERSION
    # Cache remains untruncated. Font selection precedes source token truncation.
    candidate = filter_rows(
        deepcopy(result),
        observations,
        token_count,
        settings,
        font_settings or FontSettings.from_env(),
        token_budget,
    )
    if (
        candidate["stats"]["font_filtered_lines"]
        and candidate["stats"]["input_tokens"] >= result["stats"]["input_tokens"]
    ):
        # Omission markers can cost more tokens than an isolated tiny word.
        # Do not delete information when there is no net compression benefit.
        for row in candidate["font_filter"]["rows"]:
            if row["decision"] == "drop":
                row.update(decision="keep", reason="no_net_token_saving")
        result["font_filter"] = dict(
            candidate["font_filter"], reverted_no_token_saving=True
        )
        result["stats"].update(
            input_tokens_before_font_filter=result["stats"]["input_tokens"],
            font_filtered_lines=0,
            font_filter_enabled=candidate["stats"]["font_filter_enabled"],
            font_filter_token_budget=token_budget,
        )
        return result
    return candidate
