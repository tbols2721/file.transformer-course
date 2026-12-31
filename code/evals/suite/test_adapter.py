"""The inherited harness imports scorers by its legacy top-level module name."""
import pytest
from .evaluate import harness
from .support import ROOT

@pytest.mark.eval
def test_plugin_registers_in_live_harness_dictionary(tmp_path):
    from evals.harness import run
    original=harness.SCORERS.copy()
    try:
        harness.SCORERS['suite_probe']=lambda text,item: float(text=='ok')
        class Runner:
            identity={'model':'adapter-test'}
            def generate(self,items,params): return [{'text':'ok'} for _ in items]
        item={'id':'a','metadata':{},'prompt':'probe','references':['ok']}
        result=run({'scorer':'suite_probe'},[item],Runner(),{'temperature':0},tmp_path/'out',tmp_path/'cache')
        assert result['accuracy']['mean']==1
    finally:
        harness.SCORERS.clear(); harness.SCORERS.update(original)


@pytest.mark.regression
def test_translation_adapter_loads_checkpoint_weights(monkeypatch):
    import torch
    from .evaluate import TranslationRunner
    import wmt14.prepare_data
    # Isolate tokenizer I/O; assert the real adapter has the real saved tensors.
    monkeypatch.setattr(wmt14.prepare_data,'load_spm',lambda path:object())
    runner=TranslationRunner('cpu')
    ck=torch.load(ROOT/'code/evals/suite/goldens/translation.pt',map_location='cpu',weights_only=True)
    for key,value in runner.model.state_dict().items():
        torch.testing.assert_close(value,ck['model'][key],atol=0,rtol=0)
