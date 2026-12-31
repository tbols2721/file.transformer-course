import math
import pytest
from .training import measure


@pytest.mark.training
@pytest.mark.parametrize('kind', ['gpt','translation'])
def test_one_batch_loss_and_gradients(kind):
    row = measure(kind)
    assert row['final'] < .05
    assert 0 < row['grad_min'] <= row['grad_max'] < 20
    assert row['clipped_max'] <= 1.00001
    # The GPT's small logits start near uniform; the paper initialization is larger.
    if kind == 'gpt': assert abs(row['initial']-math.log(16)) < .3
    else: assert 0 < row['initial'] < 2*math.log(16)


@pytest.mark.training
@pytest.mark.gpu
@pytest.mark.spark
@pytest.mark.parametrize('kind', ['gpt','translation'])
def test_spark_training_progress_floor(kind):
    row = measure(kind, device='cuda')
    assert row['final'] < .05
    assert row['tokens_per_second'] > 20  # Deliberately a stall detector, not an advertised benchmark.
