"""Shared by the tests of the arm program."""
import pytest
import torch

from so101_stacking.eyes import Student
from so101_stacking.train import load


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    """An untrained student."""
    torch.manual_seed(0)
    config = load("configs/train/student.yaml", ["student.eye=small"])
    student = Student(24, 24, 6, **config["student"])
    path = tmp_path_factory.mktemp("student") / "student.pt"
    torch.save({"student": student.state_dict(), "config": config, "sizes": [24, 24]}, path)
    return path
