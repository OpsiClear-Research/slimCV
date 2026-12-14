"""Real LLVM checks: production changes must fail even with all controls caught."""
import json

import pytest

pytest.importorskip('z3')
from formal.smt import llvm_ir, verify_mask_equiv as masks
from formal.smt.checks import MASK_CONTROLS, MASK_PROOFS

pytestmark = pytest.mark.skipif(not llvm_ir.find_clang(), reason='requires clang++ for AVX2 LLVM IR')


def test_mask_kernelverify_proofs_and_counterexamples(capsys):
    result = masks.main(['--kernelverify'])
    payload = json.loads(capsys.readouterr().out)
    assert result == 0 and payload['passed'] is True, payload
    statuses = {row['name']: row['status'] for row in payload['checks']}
    assert all(statuses[name] == 'proved' for name in MASK_PROOFS)
    assert all(statuses[name] == 'caught' for name in MASK_CONTROLS)


def _mutated_checks(tmp_path, monkeypatch, capsys, edits):
    for name in ('src/pipeline_dense.hpp', 'src/pipeline_avx2.cpp', 'src/pipeline_gpu.cpp', 'gpu/pipeline_cuda.hpp'):
        source = (masks.ROOT / name).read_text(encoding='utf-8')
        for old, new in edits.get(name, ()):
            assert source.count(old) == 1
            source = source.replace(old, new)
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding='utf-8')
    monkeypatch.setattr(masks, 'ROOT', tmp_path)
    result = masks.main(['--json'])
    payload = json.loads(capsys.readouterr().out)
    assert result != 0 and payload['passed'] is False
    statuses = {row['name']: row['status'] for row in payload['checks']}
    assert all(statuses.get(name) == 'CAUGHT' for name in MASK_CONTROLS), payload
    return statuses


def test_bad_true_byte_and_offset_fail_despite_caught_mutants(tmp_path, monkeypatch, capsys):
    statuses = _mutated_checks(tmp_path, monkeypatch, capsys, {
        'src/pipeline_avx2.cpp': [('_mm256_min_epu8(d, _mm256_set1_epi8(1))',
                                   '_mm256_min_epu8(d, _mm256_set1_epi8(2))')],
        'gpu/pipeline_cuda.hpp': [('[(top+ty)*columns+bx] = bits;', '[(top+ty)*columns] = bits;')],
    })
    assert statuses.get('mask.native.avx2') == 'FAILED'
    assert statuses.get('mask.cuda.stencil') == 'FAILED'


def test_last_tile_column_and_publication_mode_fail_independently(tmp_path, monkeypatch, capsys):
    # Seven bits lose the 128th word only on widths 4065..4096. Even if
    # planning is correct, publish must also honor its selected mode.
    statuses = _mutated_checks(tmp_path, monkeypatch, capsys, {
        'gpu/pipeline_cuda.hpp': [
            ('const int columns = (w+tile_width-1)/tile_width;',
             'const int columns = ((w+tile_width-1)/tile_width) & 127;'),
        ],
        'src/pipeline_gpu.cpp': [('if (!passes.back().params.pack) {', 'if (passes.back().params.pack) {')],
    })
    assert statuses.get('mask.cuda.stencil') == 'FAILED'
    assert statuses.get('mask.host.unpack') == 'FAILED'


def test_tied_pack_sizes_bad_row_pitch_and_raw_true_byte_fail(tmp_path, monkeypatch, capsys):
    statuses = _mutated_checks(tmp_path, monkeypatch, capsys, {
        'src/pipeline_gpu.cpp': [
            ('if (packed < output_bytes)', 'if (packed <= output_bytes)'),
            ('layout.extent[1]%tile_width', 'false'),
        ],
        'gpu/pipeline_cuda.hpp': [
            ('static_cast<unsigned char*>(dst)[i] = static_cast<unsigned char>(x);',
             'static_cast<unsigned char*>(dst)[i] = static_cast<unsigned char>(x) << 1;'),
        ],
    })
    # Equal byte counts (32 linear pixels, or a 4-pixel stencil row) still
    # require the raw path. A size-only proof cannot detect the wrong mode.
    for name in ('mask.cuda.linear', 'mask.cuda.stencil', 'mask.host.unpack', 'mask.cuda.boolean'):
        assert statuses.get(name) == 'FAILED', statuses
