"""Compact JSON output helpers shared by inference entry points."""

from __future__ import annotations

import json
from pathlib import Path

from util.prediction_record import to_jsonable
from util.depth_prediction import build_depth_prediction


def filtered_lifted_predictions(raw_outputs, index, keep):
    """Select the MoGe estimates for the same queries as the learned lines."""
    return {
        key: raw_outputs['pred_' + key][index][keep]
        for key in ('lines3d_lifted', 'lines3d_lifted_endpoints', 'lines3d_lifted_valid', 'line_depths_lifted',
                    'lines3d_endpoints', 'lift_support_fraction', 'lift_free_space_fraction',
                    'lift_endpoints_support_fraction', 'lift_endpoints_free_space_fraction', 'lift_endpoints_valid')
        if 'pred_' + key in raw_outputs
    }


def build_simple_prediction(
    lines2d,
    scores,
    index: int,
    threshold: float,
    raw_outputs=None,
    fitted_lines3d=None,
    target=None,
    alignment=None,
):
    """Build parallel prediction arrays for one batch element."""
    sample_scores = scores[index]
    keep = sample_scores > threshold
    prediction = {
        "scores": sample_scores[keep].detach().cpu().tolist(),
        "lines2d": lines2d[index][keep].detach().cpu().tolist(),
    }
    if raw_outputs is not None and "pred_lines3d" in raw_outputs:
        prediction["lines3d"] = (
            raw_outputs["pred_lines3d"][index][keep].detach().cpu().tolist()
        )
    if fitted_lines3d is not None:
        prediction["lines3d_fitted"] = fitted_lines3d[keep].detach().cpu().tolist()
    if raw_outputs is not None:
        prediction.update(to_jsonable(filtered_lifted_predictions(raw_outputs, index, keep)))
        if "pred_lines3d_valid" in raw_outputs:
            prediction["lines3d_valid"] = raw_outputs["pred_lines3d_valid"][index][keep].detach().cpu().tolist()
        prediction.update(to_jsonable(build_depth_prediction(raw_outputs, index, target, alignment)))
    return prediction


def save_simple_prediction(path: Path, prediction) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_jsonable(prediction), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
