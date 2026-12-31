"""Teaching-stage content checks without word, heading or snippet-length quotas.

Existing lesson suites retain the identities, examples, numerical controls and
navigation. These checks reject missing/empty stages instead of measuring prose.
"""
from pathlib import Path
import re
import pytest

ROOT = Path(__file__).resolve().parents[2]
BOOK_STAGES = ('Definition.', 'Why it exists / intuition.', 'Worked example, by hand.',
               'In Python.', 'Common mistakes.', 'Where you will use this.', 'Exercises.')
ARITHMETIC_STAGES = ('Prerequisites.', 'Vocabulary.', 'Worked calculation.', 'Boundary case.',
                     'Python check.', 'Independent practice.', 'Ready for the next step?')
GRADIENT_STAGES = ('Goal.', 'Prerequisites.', 'Worked calculation.', 'Boundary case.',
                   'Runnable check.', 'Changed-input exercise.', 'Ready for the next step?', 'Next step.')
BOOKS = (
    '00_math_foundations_1_numbers_algebra_functions.md',
    '00_math_foundations_2_linear_algebra.md',
    '00_math_foundations_3_calculus_optimization.md',
    '00_math_foundations_4_probability_statistics_information.md',
    '00_cs_foundations_1_complexity_and_data_structures.md',
    '00_classical_ml_foundations.md',
)


def assert_stage_content(section, labels):
    """A named stage must have content before the next named stage."""
    for label in labels:
        marker = '**' + label + '**'
        assert section.count(marker) == 1, f'missing or duplicated stage: {label}'
        body = section.split(marker, 1)[1]
        boundaries = [body.find('**' + other + '**') for other in labels]
        boundaries = [position for position in boundaries if position >= 0]
        if boundaries:
            body = body[:min(boundaries)]
        assert body.strip(), f'empty stage: {label}'


@pytest.mark.parametrize('filename', BOOKS)
def test_existing_book_items_have_substantive_stages(filename):
    text = (ROOT/'tutorial'/filename).read_text()
    sections = re.split(r'^### \d+\. ', text, flags=re.M)[1:]
    assert sections, 'no teachable units found'
    for section in sections:
        assert_stage_content(section, BOOK_STAGES)
        assert '<details><summary>Solutions</summary>' in section


@pytest.mark.parametrize('filename,prefix,labels', [
    ('00_math_foundations_1a_arithmetic.md', 'A', ARITHMETIC_STAGES),
    ('00_math_foundations_3a_change_to_gradient.md', 'B', GRADIENT_STAGES),
])
def test_bridge_units_have_substantive_stages(filename, prefix, labels):
    text = (ROOT/'tutorial'/filename).read_text()
    sections = re.split(r'^## ' + prefix + r'\.\d+ ', text, flags=re.M)[1:]
    assert sections, 'no bridge units found'
    for section in sections:
        assert_stage_content(section, labels)
        assert '<details><summary>Explained solution' in section


@pytest.mark.parametrize('failure', ['missing', 'empty', 'duplicate'])
def test_stage_checks_reject_missing_material_without_length_measurement(failure):
    text = '**Definition.** A value.\n\n**Exercises.** Explain the value.'
    assert_stage_content(text, ['Definition.', 'Exercises.'])
    if failure == 'missing':
        text = text.replace('**Definition.**', '')
    elif failure == 'empty':
        text = text.replace('A value.', '')
    else:
        text += '\n**Definition.** Repeated.'
    with pytest.raises(AssertionError):
        assert_stage_content(text, ['Definition.', 'Exercises.'])
