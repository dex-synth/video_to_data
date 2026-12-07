"""Saved starts bind to a checkpoint and preparation. The original IK remains reproducible."""
import json

import numpy as np
import pytest

from flash_chord.h2r.controller import deployment_start
from flash_chord.h2r.inputs import sha256

WRIST = [0.2, 0.1, 0.9, 1.0, 0.0, 0.0, 0.0]  # x, y, z, qw, qx, qy, qz


def test_saved_start_identity_and_reference_override(tmp_path):
    checkpoint = tmp_path / "policy_10.safetensors"
    checkpoint.write_bytes(b"checkpoint")
    prepared = tmp_path / "prepared"
    robot = prepared / "task" / "robot"
    robot.mkdir(parents=True)
    (robot / "semantics.json").write_text(json.dumps({
        "joint_names": ["wrist", "finger"], "joint_units": ["pose_wxyz", "rad"],
        "hands": {"left": {"arm": {"joints": ["wrist"]}, "fingers": {"joints": ["finger"]}}}}))
    binding = prepared / "h2r_binding.json"
    binding.write_text(json.dumps({"task_id": "t"}))
    np.savez(prepared / "robot_reference.npz", joint_names=["wrist", "finger"], joint_q=[WRIST + [1.0]])
    with pytest.raises(FileNotFoundError, match="select_initial_hand"):
        deployment_start(checkpoint, prepared)
    original, info = deployment_start(checkpoint, prepared, "reference")
    assert deployment_start(checkpoint, prepared, "auto") == (original, info)
    assert original == {"wrist": WRIST, "finger": 1.0}

    saved = {"format": "flashchord-initial-hand-v1", "status": "verified", "task_id": "t",
             "checkpoint_sha256": sha256(checkpoint), "binding_sha256": sha256(binding),
             "initial_robot": {"finger": 0.35, "wrist": WRIST}}
    path = checkpoint.with_suffix(".initial_hand.json")
    path.write_text(json.dumps(saved))
    pose, identified = deployment_start(checkpoint, prepared)
    assert pose == saved["initial_robot"]
    assert identified == {**info, "initial_hand_sha256": sha256(path)}
    assert deployment_start(checkpoint, prepared, "reference") == (original, info)
    path.write_text(json.dumps({**saved, "status": "screen_success_only", "n_screen_success": 1}))
    assert deployment_start(checkpoint, prepared)[0] == saved["initial_robot"]
    for status in ("best_effort", "least_penetration", "verified"):
        path.write_text(json.dumps({**saved, "format": "flashchord-initial-hand-v2", "status": status}))
        assert deployment_start(checkpoint, prepared)[0] == saved["initial_robot"]
    for change, error in (({"checkpoint_sha256": "x"}, "does not match"),
                          ({"binding_sha256": "x"}, "does not match"),
                          ({"initial_robot": {"wrist": [0.4, *WRIST[1:]], "finger": 0.35}}, "changes the wrist"),
                          ({"status": "no_verified_candidate"}, "No verified initial hand")):
        path.write_text(json.dumps({**saved, **change}))
        with pytest.raises(ValueError, match=error):
            deployment_start(checkpoint, prepared)


def test_candidate_priority():
    from flash_chord.h2r.select_initial_hand import Candidate

    admissible = Candidate(0.35, 0.01, 0, 8, 1.1)
    inadmissible = Candidate(0.1, 0.021, 8, 8, 0.3)
    successful = Candidate(0.3, 0.02, 1, 8, 1.8)
    larger_error = Candidate(0.6, 0.0, 0, 8, 2.0)
    deeper = Candidate(0.0, 0.03, 8, 8, 0.2)
    candidates = [inadmissible, deeper, larger_error, successful, admissible]
    assert sorted(candidates, key=lambda c: c.rank(.02)) == [
        successful, admissible, larger_error, inadmissible, deeper]
