import csv
import subprocess
import sys

import numpy as np
import pytest

import bme6145_scoring_demo as demo


def test_featurewise_monotonic():
    axes = [np.linspace(lo, hi, 11) for lo, hi in demo.BOUNDS]
    scores = np.empty((11,) * 4)
    for index in np.ndindex(scores.shape):
        scores[index] = demo.score([axis[i] for axis, i in zip(axes, index)])[2]
    for axis in range(4):
        np.testing.assert_array_less(np.diff(scores, axis=axis), 1e-12)


def test_endpoints_and_example():
    np.testing.assert_allclose(demo.score(demo.BOUNDS[:, 0])[2], .9583740234375)
    np.testing.assert_allclose(demo.score(demo.BOUNDS[:, 1])[2], .0416259765625)
    x, rules, confidence, decision = demo.score([.275, 3, .01, .115])
    np.testing.assert_allclose(x, [.75, 0, 0, .75])
    np.testing.assert_allclose(rules, [0, 0, 0, 0, .25, .25, 0, .25, .25])
    np.testing.assert_allclose(confidence, .435511997767857, atol=1e-12)
    if decision != 'DOWN-WEIGHT':
        pytest.fail(f'Incorrect worked decision: {decision}')
    # Unlike the max-only model, motion alone cannot drive the EEG fully to Low.
    np.testing.assert_allclose(demo.infer(0, 1)[1], .5)


@pytest.mark.parametrize('mains', [50, 60])
def test_mains_band(mains):
    epoch = demo.synthesize(mains)
    target = demo.extract(epoch, mains)[2]
    other = demo.extract(epoch, 110-mains)[2]
    np.testing.assert_array_less(other, target)


def test_flatline():
    with pytest.raises(ValueError, match='Flatline'):
        demo.extract(np.zeros((demo.SAMPLES, 4)), 50)


def test_missing_samples_preserve_time(tmp_path):
    source = tmp_path/'samples.csv'
    report = tmp_path/'quality.csv'
    data = demo.synthesize(50)
    with source.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_s', *demo.SIGNALS])
        for k in range(demo.SAMPLES*3):
            if k == demo.SAMPLES+10:
                continue
            writer.writerow([k/demo.FS, *data[k%demo.SAMPLES]])
    demo.process_recording(source, report, 50, None)
    with report.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    np.testing.assert_array_equal([r['start_s'] for r in rows], ['0','30','60'])
    np.testing.assert_array_equal([r['samples'] for r in rows], ['7680','7679','7680'])
    if rows[1]['decision'] != 'FLAG' or rows[1]['confidence'] or rows[0]['confidence'] != rows[2]['confidence']:
        pytest.fail(f'Invalid flags or alignment: {rows}')


@pytest.mark.parametrize('data,reason', [('','CSV requires'), ('eeg,ax\n1,2\n','CSV requires'),
                                        ('eeg,ax,ay,az\n','no samples')])
def test_bad_input(tmp_path, data, reason):
    p = tmp_path/'bad.csv'
    p.write_text(data)
    out = tmp_path/'out.csv'
    out.write_text('preserved')
    with pytest.raises(ValueError, match=reason):
        demo.process_recording(p, out, 50, None)
    if out.read_text() != 'preserved':
        pytest.fail('Invalid input replaced the prior report')


def test_nan_flags_epoch():
    data = demo.synthesize(50)
    data[10, 0] = np.nan
    row = demo.report_epoch(0, data, 50, None)
    if row['decision'] != 'FLAG' or 'confidence' in row or 'finite' not in row['reason']:
        pytest.fail(f'Unexpected NaN result: {row}')


def test_epochs_requires_generator():
    run = subprocess.run([sys.executable, demo.__file__, '--epochs', '8'], capture_output=True, text=True)
    if run.returncode == 0 or '--epochs requires --generate-night' not in run.stderr:
        pytest.fail('Unexpected --epochs syntax outcome')


def test_sensitivity_compares_decisions(tmp_path):
    output = tmp_path/'sensitivity.csv'
    raw = demo.BOUNDS[:, 0]
    demo.sensitivity(2, [(raw, demo.score(raw)[3])], output)
    with output.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    thresholds = [row for row in rows if 'threshold' in row['scenario']]
    np.testing.assert_array_equal([int(row['changed']) for row in thresholds], [0]*4)
    if len(rows) != 20:
        pytest.fail('Expected 16 bound and four threshold perturbations')
