"""Block reduction values, dtypes and reducer arguments."""
import argparse
import hashlib
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys

import pytest
if __package__:
    from .block_reduce_cases import API, STAGE, UNASSESSED, cases, fixture, error_limits
    from .test_moments_public import original_runtime, metadata
    from .test_moments_derived_public import observe, result_record
else:
    from block_reduce_cases import API, STAGE, UNASSESSED, cases, fixture, error_limits
    from test_moments_public import original_runtime, metadata
    from test_moments_derived_public import observe, result_record

CASES = cases()
PINS = {
    'skimage/measure/block.py': '6f87615de79a8817ab3e6169363b66e762afc119880723c8d54f98d12e60c2ce',
    'skimage/util/shape.py': 'fc9ab1bdc09fa464828b6ee3ce96e610d04606b90c13a3ed58f80138e65c876b',
}
NUMPY_PINS = {
    '1.24.4': ('numpy/core', '1f7d40d18bd6b1cfde33db24abcfc0ecbdd480ca828d772cd19d2997145080dd', '9cdb028ec03cf85ce05f5ef380a1bbc697d25dc426a67ca319ef15cb92e5618a'),
    '2.5.4': ('numpy/_core', '09b04d56271fa78c43f6aca66ec06c802b0b22b026ae2fa6153575459b6dab53', '724facf7e63c5b8fcc2fac14bf31a02cb048d9e28f516d86502ba5077a425476'),
}


def runtime():
    np, _, record = original_runtime()
    prefix, numeric, methods = NUMPY_PINS[np.__version__]
    pins = dict(PINS, **{prefix+'/fromnumeric.py': numeric, prefix+'/_methods.py': methods})
    sources = {}
    for name, expected in pins.items():
        dist = importlib.metadata.distribution('scikit-image' if name.startswith('skimage/') else 'numpy')
        raw = Path(dist.locate_file(name)).read_bytes()
        assert hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() == expected
        sources[name] = dict(raw_sha256=hashlib.sha256(raw).hexdigest(), canonical_lf_sha256=expected)
    record['block_sources'] = sources
    return np, importlib.import_module('skimage.measure.block'), record


def encode(value, np):
    if isinstance(value, (np.ndarray, np.generic)): return result_record(value)
    return value


def reference_case(spec, np, original):
    image, options, events = fixture(spec, np); captured = {}; prior = sys.getprofile()
    before = encode(image, np)
    def capture(frame, event, arg):
        if event == 'return' and frame.f_code is original.block_reduce.__code__:
            captured['blocked'] = frame.f_locals.get('blocked')
    sys.setprofile(capture)
    try: observed = observe(original.block_reduce, image, options, spec['policy'], np)
    finally: sys.setprofile(prior)
    return image, options, events, captured, observed, before


def validate(spec, captured, observed, np):
    result, error, _, checks = observed
    assert checks['state_unchanged']
    if spec['outcome'] != 'source': assert (error is None) == (spec['outcome'] == 'return'), (spec['id'], error)
    if error is not None: return None
    assert type(result) is np.ndarray or isinstance(result, np.generic)
    with np.errstate(all='ignore'): return error_limits(spec, captured.get('blocked'), result, np)


def compare(actual, expected, bound, np):
    assert metadata(actual) == metadata(expected)
    if expected.dtype.kind not in 'fc':
        np.testing.assert_array_equal(actual, expected); return
    components = ((actual.real, expected.real), (actual.imag, expected.imag)) if expected.dtype.kind == 'c' else ((actual, expected),)
    for a, e in components:
        for mask in (np.isnan, np.isposinf, np.isneginf): np.testing.assert_array_equal(mask(a), mask(e))
        finite = np.isfinite(e)
        assert np.all(np.abs(np.asarray(a[finite], dtype=np.float64)-np.asarray(e[finite], dtype=np.float64)) <= bound[finite])
        zeros = finite & (e == 0)
        np.testing.assert_array_equal(np.signbit(a[zeros]), np.signbit(e[zeros]))
        exact = finite & (bound == 0)
        np.testing.assert_array_equal(a[exact], e[exact])


if __package__:
    from .test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records
else:
    from test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-rk;OONBY5&kbew*kH+Q9&*_WY0km<T988pS?ocQp1+Jr}OylVM&%n7S;C5?Ceh4u?H=q%vbTN2U%ok{=KsO+p}BiuG_5s^"
    b"r<~;HV>axe{SUJ;S+xlpC49)lk_8gBmJZMyU_pYGfc=w6T0%x>T{UHD7B{T<+9YA^XaEVG%6=08bzk0x2Qcsv_iB&{bMPal*"
    b"IhrveXVpY=?Q4l%=hxN@<4587@b#GK%^`Vx|t&M_e;`-gYs+H*RdSyj$BfT3aHwySZJ9xp8(kw`(-FL~eI;yB2dR#ogSl(cB"
    b"Wb-OcSP<mNY>O1CARo#x33Lv^KXO|`IwtD13RwJt%^t<kFHTGpIPYq^8E8Bm3BM9WIBqOME9J)xv<LfX<fUX<Kdq^h;9S<MT"
    b"{8TZyYQ9B#x$_UMU=_*!Lp4F@%MJU(KYGvV9S@BSARH$X@TGT|8ByX>4!>uiJ_)~)AbWjb=g{=aQ;aBc4zZj@wLGj`=Pf^#5"
    b"2}4Q;@MzB@{Gy#M%b{N;fDYr!(uNvGzo7kCu7`5UrteU%f_mIf{bs;=$_i13Ny0FKyUNy_2|IM48FzI7v@0fBjx?QU$3&23k"
    b"Y4Cs*P*=(q6xAA?a(sRANq6rz4mr&FQ)dFXv{ALHgO%%JfRiz0Z$Tu7=Z!Uto8xunv7-ev;n}NmE}~!1pueE@bsWydM*!7kN"
    b"tPrKJ+i<_Ksm16mG8XLC}cbOmL%Sj1`;+x|?=*krrm2lB>CiotKl}-aeykN@IQp!9BWe>-yc>dT-Q5?Xc*O+`Q27(g&sGT&l"
    b"B9H%;p@Z2)zNWJ9zeb016)8f1rL8)FZHR_RQtsDXu<o@J`-THCxd`$lha<{qH`ST%_=kz$Sz#Hwh(_aus^jg)b@_PBjIJ)Wp"
    b"Ks9szSs-LJHFc{={V!>BIb)xM{unj|snYKZdw25rZh4N^b1v)ObfoAp0un{Tk5N$JnU%Jg<y9Dir1Q**q<}dEeAwRXmU(EmD"
    b"S5)eUGXBo+JJd(~fj2(MzD9me3WE8I`2oM0*&5<6-(h4T{AlVI<dXEC@rU?1H@<fZ<H>ZqbNm5~`@{T!n>wjfz^h`j5_q2Th"
    b"xw`aTpxRO;BRr0crwqOYM-(-nmr8vP8*={$!NMxlQQ+yj0$2&s=ui|8j{+Bo;FU${!)D%)_t9>4cML})^CpX1u9)T@V)_qgZ"
    b")RO?=vV>HM2!)ZexiO#w{)nVmft7gSbc)kH~EiP0Lf*_s(ok66)76h}^m&28CPUV<YBvZXf&)P1{qM^5<c1;M4JA{wVOrqW%"
    b"N_sRlLHwSCjS<u1Nh*f695NF9tP8aZU0IN-tIA_c;m1MJ|^1tfQ9c!5dV=MEVwV9Fm_or{G%QLLdF++!5<Y7*kG$iu4;1jQD"
    b"j%Cx;=Y5iKK<q+4!v}CzEz~#98x&C2%%pcnGsokSn>rH2#uzt`78fwOP(lXgtj}=Tk_fIuezV@(veuJ~6<uUHT#>WjdHtMZA"
    b"^y^>ViM$nxyo>XZ_i4*@De_jg9C;rx-S_VKexUKgVcoeGx7)k($WDk%2u+Ah2%Zo<B78!8lE6_SlZ3t+*>9aGMhYW|k;an1?"
    b"Xe`Wq|YJiLJ+RnyUP9!DywYQZr<+D{%~jyt=cq?t+RJ*e>k>bbEmB8)g9U&4z1pG${Mxrm$3ybYCY{?rvQJ(`nQ&6*y;+ZG7"
    b"Ak24_Jnnbcm>-y5%lJXeC4@(_BgiVx<~74Dp8h+3g2xpOv*u`v`%Edvv?C-zn2KU5oF#*>Ga!B)Welh(`C<@rl(Kvz@>HP7W"
    b">jA8@akU~p*ngIip;?osv4i^G@4N1jk5O7W$;PVaXqM|6eme|37_`*T5f=T?!O4!w(DBVeSI4bhhoT-)#<(r{mtMPZA{e{r8"
    b"pMN|+n78E+tI`>D4$*QDImXu1+Q6o!6r4E0xR5bV(t&CEPDXqeXyJGCGfc}(5I^CulvzZHgZxe^f_-^0J%6}{Ub0uiH?eoTc"
    b"fgRN5`{tjXC8oy)gd=sA;^-pB8pMj9q`_*x?@Xh>d#$TXe~(;9A~a;tRNm;AO;{`85EqVyDI|CZg6V7!xi|<v4pJ`;5*%Iy="
    b"Y?aIhai~F2B{YZ5ywH~;vj|*6}n@<c`z@6>1+_n76IesIE-YA!;q?`#+QWpuu2BBFugF$B4k`1hoQ^E2rmg3nFp-GFo<3lW)"
    b"U<vK^%r5i^B-PB$GT~#D;D$Jq+`@Q_trT!f-;?rG%}IR(_j_MT6AN<%3~Z@RI(~%WqR`@a7eyIT#fljZyEthQ%(t_VmHaZ&P"
    b"?~``o{+nZ-L0GF(JPbDn-Uwc$43wUFUPCD~U@KZVD%Utj;r?YiZgl<UXz7L_E}wQt&{cbA2h?X$xwes$MhHzBm{#qC0r__}^"
    b"oyLV2$$DQ^lu;1hR#(~|bX1J_b{Q|*wi0S^;h0V)fce`#EX1;m~z(4NS$7I#_5>=<n^+_3zXANSyJ0598CgV9?qLRsYjt4d}"
    b"O*ruc8BdwMXfU;(%EvSp$1u&4@%(ALncv%#aU#1W3WxsF(0M!Ryq|Us-i1F%Q)k}YG$gPNH0g=O>`+D@J05h0$ZSZI6;=$&B"
    b"efU~Yiluni|`GRt|8+J5DJERJk%R=MaB~gRSGiod(+51IrnUv?S28;hcQ*<kG+>T4th%vzy9iW?)|m!zBBwzT)RVmU)`=wYU"
    b")b^&Sv$Gu*l(E%b|U0yVo`=_J`K2w=O@j&okkiNV6*~%7oJ>6fpXHcBDq3fFrnly7e~<(`hJRQ7GVqzR?9{6q@?-bul-VLH3"
    b"G)J|DiN8M!=r#R6x%;tba`e9Zg%|M0A%%$l#TGst?zS<X1C`CJw=_{B?E)HrMUTgN-|TG!3V%;8kCNNfVR#}c_m_WkbBe2sf"
    b"V$?BI(6Z3n+Vl#(*-)%2j8x{FWD)Fl3kk~vDTc}FTSrbJETpq1zo?$v&)d+-7h~FC)+vyDE?}xT;w(~~CsLe(z^R(U`deyuA"
    b"`lWHN%i@jU4&Led)Aw&eyqN%xi4)5*jAa&FRc=CP!OLFD5$9!$-^;x89%)*i`*XP(*-N*#Bg12k%l;61RwJ`a%P}g0|F>a0*"
    b"_i0*gkz$ola5pQ@x<d)9=)vr^mGD}w%18}$}k=ESIw^(0*(2-O|doYi`q1Hy>abh|0{Ucf2z%4_N`O-@gDD;(kMOeof=aX<8"
    b"Yjq#+j!oaI`+AJ?_p_+cZPIDJtBmM|UdvOW*Gredwq1|Nal0)2<B"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure.block')
    image, options, events, captured, observed, before = reference_case(spec, np, original)
    bound = validate(spec, captured, observed, np)
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare(actual, expected, bound, np)


@pytest.mark.parametrize("api", ('block_reduce',))
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'block_reduce', reference_measure_case,
                          compare_public_result, STANDALONE)


def reference_only(output):
    assert sys.flags.optimize == 0 and not any(n == 'slimcv' or n.startswith('slimcv.') for n in sys.modules)
    output.mkdir(); np, original, record = runtime()
    (output/'runtime.json').write_text(json.dumps(record, indent=2)+'\n')
    rows = []
    with (output/'journal.jsonl').open('x') as journal:
        for spec in CASES:
            image, options, events, captured, observed, before = reference_case(spec, np, original)
            result, error, warnings, checks = observed
            row = dict(id=spec['id'], spec=spec, input=before, input_after=encode(image, np),
                       blocked=encode(captured.get('blocked'), np), result=encode(result, np),
                       error=error, warnings=warnings, checks=checks, events=events)
            journal.write(json.dumps(row)+'\n'); journal.flush()
            bound = validate(spec, captured, observed, np)
            if error is None: compare(result, result, bound, np)
            rows.append(dict(id=spec['id'], error=error, warnings=warnings))
    assert not any(n == 'slimcv' or n.startswith('slimcv.') for n in sys.modules)
    (output/'summary.json').write_text(json.dumps(dict(status='ORIGINAL_ONLY', cases=len(rows),
        returns=sum(r['error'] is None for r in rows), errors=sum(r['error'] is not None for r in rows),
        native_coverage=0, rows=rows, unassessed=UNASSESSED), indent=2)+'\n')
    print('original-only', len(rows), 'PASS', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--reference-only', action='store_true', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); reference_only(args.output)
