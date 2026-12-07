"""Optional per-field diagnostics for the detailed ExtractBench report."""

from collections.abc import Sequence, Set

from extract_bench.evaluation.metrics.extract.unified_evidence_metric import (
    EvidenceTarget,
    GradedCell,
    PageBBox,
    ValueCell,
    build_evidence_targets,
    build_rule_indexes,
    index_citations,
    iou_xywh,
    touching_union,
)
from extract_bench.schemas.evaluation import GroundingDiagnostic, ReportLocation
from extract_bench.schemas.extract_output import FieldCitation
from extract_bench.test_cases.schema import ExtractFieldTestRule


def _locations(boxes: Sequence[PageBBox], pages: Set[int]) -> list[ReportLocation]:
    boxed = {page for page, _ in boxes}
    locations: list[ReportLocation] = list(boxes)
    locations.extend((page, None) for page in sorted(pages - boxed))
    return locations


def _best_iou(targets: Sequence[EvidenceTarget], pred: Sequence[PageBBox]) -> float:
    """Geometric overlap only. The scorer also requires value and envelope-part matches."""
    best = 0.0
    for page, box, parts in targets:
        boxes = [pb for pp, pb in pred if pp == page]
        if len(parts) > 0:
            union = touching_union(box, boxes)
            if union is not None:
                boxes.append(union)
        for candidate in boxes:
            best = max(best, iou_xywh(box, candidate))
    return best


def build_grounding_diagnostics(
    values: Sequence[ValueCell],
    graded: Sequence[GradedCell],
    rules: list[ExtractFieldTestRule],
    citations: list[FieldCitation],
    *,
    on_time: bool,
) -> list[GroundingDiagnostic]:
    """Join grounding claims to Value F1 alignments, including fields missing a citation."""
    # Graded cells form an ordered subsequence. A literal dotted key and
    # a nested key can print the same path but have different verdicts.
    claims = iter(graded)
    pending = next(claims, None)
    _, gt_boxes, gt_pages, _ = build_rule_indexes(rules)
    pred_boxes, pred_pages = index_citations(citations)
    field_targets = build_evidence_targets(rules)
    annotated = {rule.field_path for rule in rules}
    no_pages: frozenset[int] = frozenset()
    remaining_gt = set(gt_pages)
    remaining_pred = set(pred_pages)
    rows = []
    for value in values:
        gt, pred = value.gt_path, value.pred_path
        if gt not in annotated and pred not in pred_pages:
            continue
        cell = None
        if pending is not None and (pending.gt_path, pending.pred_path) == (gt, pred):
            cell = pending
            pending = next(claims, None)
        if gt is not None:
            remaining_gt.discard(gt)
        if pred is not None:
            remaining_pred.discard(pred)
        targets: Sequence[EvidenceTarget] = field_targets.get(gt, ()) if gt is not None else ()
        boxes: Sequence[PageBBox] = gt_boxes.get(gt, ()) if gt is not None else ()
        pages = gt_pages.get(gt, no_pages) if gt is not None else no_pages
        if value.eligible_evidence is not None:
            # The accepted answer can have different locations from the canonical one.
            targets = [t for group in value.eligible_evidence for t in group.targets]
            boxes = [(b.page, b.box) for group in value.eligible_evidence for b in group.boxes]
            pages = {p for group in value.eligible_evidence for p in group.pages}
        rows.append(
            GroundingDiagnostic(
                gt_path=gt,
                pred_path=pred,
                value_pass=on_time and value.value_correct,
                page_pass=on_time and cell.page_correct if cell is not None and cell.page_claim else None,
                grounded_pass=on_time and cell.grounded_correct if cell is not None and cell.grounded_claim else None,
                iou=_best_iou(targets, cell.pred_boxes) if cell is not None and cell.grounded_claim else None,
                gt=_locations(boxes, pages),
                pred=_locations(pred_boxes.get(pred, ()), pred_pages.get(pred, no_pages)) if pred is not None else [],
            ),
        )
    # Containers and scalar-array elements may have citations but no
    # independent cell in the unified score. Keep their overlays ungraded.
    for path in sorted(remaining_gt):
        rows.append(GroundingDiagnostic(gt_path=path, gt=_locations(gt_boxes.get(path, ()), gt_pages[path])))
    for path in sorted(remaining_pred):
        rows.append(GroundingDiagnostic(pred_path=path, pred=_locations(pred_boxes.get(path, ()), pred_pages[path])))
    return rows
