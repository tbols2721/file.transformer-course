"""Independent numeric oracles and real reader runs in a temporary portfolio."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import nn1a


@pytest.mark.parametrize('x,w,b,y,eta,expected', [
    ((2,1),(0,0),-2,1,.5,(-2,0,1,1,(1,.5),-1.5,1,1)),
    ((2,1),(1,0),0,0,.5,(2,1,1,-1,(0,-.5),-.5,-1,0)),
    ((2,1),(1,0),0,1,.5,(2,1,0,1,(1,0),0,2,1)),
    ((0,0),(2,-1),0,0,.5,(0,1,1,-1,(2,-1),-.5,-.5,0)),
    ((1,),(0,),-5,1,.5,(-5,0,1,1,(.5,),-4.5,-4,0)),
    ((0,2),(4,0),-2,1,.25,(-2,0,1,1,(4,.5),-1.75,-.75,0)),
    ((1,),(1,),0,0,.5,(1,1,1,-1,(.5,),-.5,0,1)),
    ((1,2),(0,0),-1,1,.25,(-1,0,1,1,(.25,.5),-.75,.5,1)),
    ((-2,),(0,),-1,1,.5,(-1,0,1,1,(-1,),-.5,1.5,1)),
    ((0,),(0,),0,1,.5,(0,1,0,1,(0,),0,0,1)),
])
def test_exact_update(x,w,b,y,eta,expected):
    result = nn1a.update(x,w,b,y,eta)
    assert tuple(vars(result).values()) == expected
    assert tuple(x) == x and tuple(w) == w


@pytest.mark.parametrize('value,target,expected', [(-2,1,(0,1)),(2,1,(1,0)),(0,0,(1,1)),(0,1,(1,0))])
def test_score_label_loss(value,target,expected):
    pred = nn1a.predict(value)
    assert (pred,int(pred!=target)) == expected


def test_negative_controls():
    # Independent deliberately wrong rules must fail the false-positive oracle.
    x=(2,1); w=(1,0); b=0; eta=.5; target=0; t=-1
    reversed_w=tuple(a-eta*t*v for a,v in zip(w,x))
    assert nn1a.score(x,reversed_w,b-eta*t) == 5
    assert nn1a.predict(5) != target
    raw_w=tuple(a+eta*target*v for a,v in zip(w,x))
    assert nn1a.score(x,raw_w,b+eta*target) == 2
    assert nn1a.predict(2) != target
    # Using margin<=0 would incorrectly update a correct positive at equality.
    correct=nn1a.update((0,),(0,),0,1)
    assert correct.mistake == 0 and correct.bias == 0


@pytest.mark.parametrize('target', [-1,2,.5,-1.0,2.0,float('nan'),float('inf'),'1'])
def test_reject_mixed_encoding(target):
    with pytest.raises(ValueError): nn1a.update((1,),(0,),0,target)


@pytest.mark.parametrize('x,w,b,eta', [((1,),(),0,.5),((),(),0,.5),((float('nan'),),(1,),0,.5),((1,),(1,),float('inf'),.5),((1,),(1,),0,0),((1,),(1,),0,-1),((1,),(1,),0,float('nan'))])
def test_invalid_inputs(x,w,b,eta):
    with pytest.raises(ValueError): nn1a.update(x,w,b,1,eta)


@pytest.mark.parametrize('x,w,expected', [(3,2,6),(0,2,0),(3,-2,-6),(-3,-2,6),(3,0,0),(5,3,15),(2,3,6),(4,-3,-12),(0,-3,0),(-4,-3,12)])
def test_contribution_and_exercises(x,w,expected):
    assert nn1a.score((x,),(w,),0) == expected


@pytest.mark.parametrize('x,w,b,expected', [((3,2),(2,-1),0,4),((1,6),(2,-1),0,-4),((2,3),(2,-1),0,1),((2,6),(2,-1),0,-2),((0,),(2,),-3,-3),((2,),(2,),-3,1),((3,),(2,),-3,3),((2,),(2,),-1,3),((0,),(-2,),1,1),((3,),(-2,),1,-5),((0,),(-2,),4,4),((3,),(-2,),4,-2),((0,),(1,),-1,-1),((2,),(1,),-1,1)])
def test_hand_scores(x,w,b,expected):
    assert nn1a.score(x,w,b) == expected


@pytest.mark.parametrize('s,expected', [(-1,0),(0,1),(5,1),(-3,0)])
def test_threshold_exercises(s,expected):
    assert nn1a.predict(s) == expected


def test_square_terms():
    assert (-2)*(-2) == 4 and 0*0 == 0


def test_encodings():
    assert [nn1a.signed_label(y) for y in (0,1,1,0,0)] == [-1,1,1,-1,-1]


def test_dataset_counterexample_and_representability():
    step=nn1a.update((1,),(0,),-.5,1)
    assert (step.weights,step.bias)==((.5,),0)
    assert [nn1a.predict(nn1a.score((x,),(0,),-.5)) for x in (1,0)] == [0,0]
    assert [nn1a.predict(nn1a.score((x,),step.weights,step.bias)) for x in (1,0)] == [1,1]
    assert [nn1a.predict(nn1a.score((x,),(1,),-.5)) for x in (1,0)] == [1,0]


def load_reader():
    spec=importlib.util.spec_from_file_location('nn1a_reader',ROOT/'code/research/lesson.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    return reader


def test_each_printed_example_and_reader_pairing():
    reader=load_reader()
    book=(ROOT/'tutorial/00_nn_foundations_1a_prediction_and_update.md').read_text()
    blocks=[block for section in reader.split_sections(book) for block in reader.run_blocks(section.text)]
    assert len(blocks)==len(nn1a.UNITS)
    for unit,block in zip(nn1a.UNITS,blocks):
        assert f'--unit {unit}' in block.command
        actual=subprocess.check_output([sys.executable,str(HERE/'nn1a.py'),'--unit',unit],text=True)
        assert actual==block.expected


def test_real_reader_temporary_portfolio(tmp_path):
    reader=load_reader()
    (tmp_path/'work').mkdir();(tmp_path/'tutorial').mkdir();(tmp_path/'code/nn').mkdir(parents=True)
    (tmp_path/'code/research').mkdir();(tmp_path/'.venv/bin').mkdir(parents=True)
    (tmp_path/'.venv/bin/python').symlink_to(sys.executable)
    name='00_nn_foundations_1a_prediction_and_update.md'
    shutil.copy(ROOT/'tutorial'/name,tmp_path/'tutorial'/name)
    shutil.copy(HERE/'nn1a.py',tmp_path/'code/nn/nn1a.py')
    for name2 in ('research_log_template.md','notes_template.md'):
        shutil.copy(ROOT/'code/research'/name2,tmp_path/'code/research'/name2)
    (tmp_path/'tutorial/00_START_HERE.md').write_text(f'[NN1A]({name})\n')
    identifier='day0/nn_foundations_1a_prediction_and_update'
    def cli(*args,stdin=''):
        return subprocess.run([sys.executable,str(ROOT/'code/research/lesson.py'),*args,'--root',str(tmp_path)],input=stdin,text=True,capture_output=True,timeout=20)
    assert identifier in reader.catalogue(tmp_path)
    assert identifier in cli('list').stdout
    sections=reader.split_sections((tmp_path/'tutorial'/name).read_text())
    folder=reader.work_path(tmp_path,identifier)
    indices=[i+1 for i,s in enumerate(sections) if list(reader.run_blocks(s.text))]
    blocked=cli(identifier,'--run-section',str(indices[0]),'--yes')
    assert blocked.returncode==2 and 'Prediction' in blocked.stdout
    (folder/'log.md').write_text('Prediction: repairing one example can break another.\n')
    for index in indices:
        run=cli(identifier,'--run-section',str(index),'--yes')
        assert run.returncode==0,run.stderr
        assert 'same' in run.stdout and 'different' not in run.stdout
    assert len(list((folder/'raw').glob('*.txt')))==len(nn1a.UNITS)
    nav=cli(identifier,stdin='n\nq\n')
    assert nav.returncode==0
    state=json.loads((folder/'.progress.json').read_text())
    saved=state['section']
    assert state['version']==2 and len(state['runs'])==len(nn1a.UNITS)
    resumed=cli(identifier,stdin='q\n')
    assert resumed.returncode==0
    assert json.loads((folder/'.progress.json').read_text())['section']==saved


@pytest.mark.parametrize('target,label,expected', [
    (0.0,-1, 'before score=-2 prediction=0 target=0.0 mistake=0\nlabel=-1 weights=0,0 bias=-2\nafter score=-2 prediction=0 mistake=0\n'),
    (1.0,1, 'before score=-2 prediction=0 target=1.0 mistake=1\nlabel=+1 weights=1,0.5 bias=-1.5\nafter score=1 prediction=1 mistake=0\n'),
])
def test_accepted_float_labels_are_integer_and_printable(target,label,expected,capsys):
    assert type(nn1a.signed_label(target)) is int
    assert nn1a.signed_label(target)==label
    step=nn1a.update((2,1),(0,0),-2,target)
    assert type(step.label) is int
    assert step==nn1a.update((2,1),(0,0),-2,int(target))
    nn1a.show_step((2,1),(0,0),-2,target)
    assert capsys.readouterr().out==expected


def navigation_fingerprints(reader,text):
    titles=[section.title for section in reader.split_sections(text)]
    anchors=re.findall(r'<a id="([^"]+)"',text)
    return {'titles_sha256':hashlib.sha256(json.dumps(titles,ensure_ascii=False).encode()).hexdigest(),
            'anchors_sha256':hashlib.sha256(json.dumps(anchors).encode()).hexdigest()}


NAVIGATION=json.loads((HERE/'fixtures/nn1a_navigation.json').read_text())['files']


@pytest.mark.parametrize('name',NAVIGATION)
def test_existing_navigation_titles_and_anchors(name):
    # Reviewed baseline fingerprints are available in source-only Spark mirrors.
    assert navigation_fingerprints(load_reader(),(ROOT/'tutorial'/name).read_text())==NAVIGATION[name]


@pytest.mark.parametrize('name',NAVIGATION)
@pytest.mark.parametrize('change',('insert','remove','reorder','rename','anchor'))
def test_navigation_fingerprints_detect_changes(name,change):
    reader=load_reader()
    text=(ROOT/'tutorial'/name).read_text()
    sections=reader.split_sections(text)
    if change=='insert':
        changed=text+'\n## Extra unreviewed heading\n'
    elif change=='remove':
        changed='\n\n'.join(section.text for section in sections[1:])
    elif change=='reorder':
        changed='\n\n'.join(section.text for section in [sections[1],sections[0],*sections[2:]])
    elif change=='rename':
        changed=text.replace(sections[0].text.splitlines()[0],'# Changed introduction',1)
    else:
        changed=text+'\n<a id="unreviewed-anchor"></a>\n'
    assert navigation_fingerprints(reader,changed)!=NAVIGATION[name]


def copy_nn1a_source(destination):
    """Copy only required source; no Git metadata or learner data enters the mirror."""
    files=('pytest.ini','code/nn/nn1a.py','code/nn/test_nn_nn1a.py',
           'code/nn/fixtures/nn1a_navigation.json','code/research/lesson.py',
           'code/research/start.py','code/research/research_log_template.md',
           'code/research/notes_template.md','tutorial/00_START_HERE.md',
           'tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md',
           'tutorial/03_neural_networks_from_zero.md',
           'tutorial/00_nn_foundations_1a_prediction_and_update.md')
    for relative in files:
        target=destination/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/relative,target)


def test_suite_in_git_free_source_copy(tmp_path):
    mirror=tmp_path/'mirror'
    copy_nn1a_source(mirror)
    assert not (mirror/'.git').exists()
    result=subprocess.run([sys.executable,'-m','pytest','code/nn/test_nn_nn1a.py',
                           '-k','not test_suite_in_git_free_source_copy','-q',
                           '-p','no:cacheprovider','--tb=short'],cwd=mirror,
                          text=True,capture_output=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
