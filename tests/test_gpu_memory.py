import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpu_memory import gpu_exclusive  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_exclusive_offloads_and_restores():
    m = torch.nn.Linear(4, 4).cuda()
    with gpu_exclusive(m):
        assert next(m.parameters()).device.type == "cpu"
    assert next(m.parameters()).device.type == "cuda"


def test_gpu_exclusive_restores_after_exception_and_ignores_none():
    m = torch.nn.Linear(2, 2)
    with pytest.raises(RuntimeError):
        with gpu_exclusive(m, None):
            raise RuntimeError("boom")
    assert next(m.parameters()).device.type == "cpu"
