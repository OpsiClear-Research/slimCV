"""Inertia tensor values for supplied and computed moments."""
import argparse
import collections
import inspect
import json
from pathlib import Path
import sys

import pytest

if __package__:
    from .inertia_tensor_cases import API, STAGE, UNASSESSED, cases, error_limits, fixture
    from .test_moments_public import original_runtime, metadata
    from .test_moments_derived_public import observe, result_record
else:
    from inertia_tensor_cases import API, STAGE, UNASSESSED, cases, error_limits, fixture
    from test_moments_public import original_runtime, metadata
    from test_moments_derived_public import observe, result_record

CASES = cases()


def reference_case(spec, np, original):
    image, options = fixture(spec, np)
    captured = {}
    code = original.inertia_tensor.__code__
    prior = sys.getprofile()

    def capture(frame, event, result):
        if event == "return" and frame.f_code is code:
            captured["mu"] = frame.f_locals.get("mu")

    sys.setprofile(capture)
    try:
        observed = observe(original.inertia_tensor, image, options, spec["policy"], np)
    finally:
        sys.setprofile(prior)
    return image, options, captured.get("mu"), observed


def validate_reference(spec, image, mu, observed, np):
    result, error, messages, checks = observed
    assert all(checks.values())
    assert (error is None) == (spec["outcome"] == "return"), (spec["id"], error)
    bound = None
    if error is None:
        assert type(result) is np.ndarray and result.shape == (image.ndim, image.ndim)
        assert result.flags.owndata and result.flags.c_contiguous and result.flags.writeable
        with np.errstate(all="ignore"):
            bound = error_limits(spec, image, mu, result, np)
        finite = np.isfinite(result)
        assert np.all(np.isfinite(bound[finite]) & (bound[finite] >= 0))
    return bound


def compare(actual, expected, bound, spec, np):
    assert metadata(actual) == metadata(expected), spec["id"]
    assert actual.flags.c_contiguous == expected.flags.c_contiguous
    assert actual.flags.f_contiguous == expected.flags.f_contiguous
    if expected.dtype.kind not in "fc":
        np.testing.assert_array_equal(actual, expected)
        return
    components = ((actual.real, expected.real), (actual.imag, expected.imag)) if expected.dtype.kind == "c" else ((actual, expected),)
    for a, e in components:
        for mask in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(mask(a), mask(e))
        finite = np.isfinite(e)
        assert np.all(np.abs(a[finite]-e[finite]) <= bound[finite]), spec["id"]
        exact = (bound == 0) & finite
        np.testing.assert_array_equal(a[exact], e[exact])
        np.testing.assert_array_equal(np.signbit(a[exact]), np.signbit(e[exact]))
        # The source repeats the same expression for each symmetric pair.
        np.testing.assert_array_equal(a, a.T)
        np.testing.assert_array_equal(np.signbit(a), np.signbit(a.T))


if __package__:
    from .test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records
else:
    from test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-rk*$&Mp84E-0M+kiG|34+`*KyEn%xeVqYiB!jkyUOq~na=X>VR`FvsXXqUv?p#P1-ooo66<jhMbdvv;%41WB~CZ9X6+~6y"
    b"l*!1`Q7`;x5ZEH-pf1r;cg-Z*W|;+3H;-MahbPqEp4B*saAdgORZj=r8Tdv0Ch&Q>Q3<#DIFEau@plk>5{Dz(WxS=b_g{MWV"
    b"FsP2UMXbU3x%v3@vIj(ilNOdHzmLYJ>ce$@15V4(OcIDk<Yl5E@T_pRwHTNkTY}Q5Rn9W6*T?Br-Y35ojU{pH$3R1O=!|gkY"
    b"`oi6B`cYuaM8!dau8H&%2EhtO&dxEW}*C*8ck^%+mqcbcadkOHMsDq84(qt$2yc@RG4!ny|KqLd&CMOEr?(Fqm2RS1$;#Y&4"
    b"}oHCXuMNHND;do2{jKM`Vu8^j`1@{20_g+Y=AZX8mnuN?!X)=_p(kQJ98Ho9NFs>dK-k3m8*r3w$xVFAHTda*_K-cSs<HZ&h"
    b"H$ajAjs}W7vy*nn0aQR%sdo%0YjOdED>@u#TYRwW&Q7xXm4t`!11;nheXSBy&am@D9fAgS+Z-%-gIEG(&CUc-5Q}6a+eNy1+"
    b"+@(wgSJvg;PK=Mq|D?c8Kvv>!*OZI2(~E#+m8C%M4#Qk|9O?vk>mdj_zySWJU+IY_4M7%ofdmwt2Hfd72A?N(sD(w1P_aLvJ"
    b"hKN6YxS1$*?CVa+;^twDKw$02x$pqwuJ~S!`}qc@MOX7}xRU@U0dx&zk#bY-X!=y=)h=JdUvx=P(*kVRT!JRAJPa66Y=)2LW"
    b"uljFCOUMDoc&2IogHE|>9fTFxbVH-NCA`?#Kcr0MUpY{&CH@!88)bU*LIvAj=&Xq@vl1&)B6$B7G<Q2}z23NaKu_^_5@^-H^"
    b"4Gy2I74brFYm&<lJ8P3V=!(vXKdNO9tY7Uq<1JxoaZ3Q2|U@8m{Na%zzClf<R<)z~ykSsA97aT=CTt8EmJxA-8uO}rv&$7jr"
    b"a!R`kbSYN^y_(%OgyXP5vx6B0k|RW6ul9VH<`A+iMny;!9g(!;$|ZO-Bt{$(ltr+ZIc7uZ9Flo=UXWxk0cx7lqZnLbU*zmU^"
    b"&PS~4d~}oU90kvDXysMSySGido=fRdYyRn6}Mt)+xc@qn-_sDW-Q2Zrn_SW#%C^`(_uRC&<MQ`!%Cn%Ew1;0b2@v7_cWz#aO"
    b"F_@bDVGJG}LyHX1a{CZO%1$*OdfprypA`&5sjTo5f;2BYfpvSjF~r`(a1+m-;s*1f|#>$yvmd@bGDg?{?%!CkvbsW!pW96G#"
    b"F?KI5b87`YKT#Y7yc!eRb6ymLJq1v`M<osa3#f!YG(drGOI_wcvBaaA_rX7))_%rL9)^nf@*59go4zf@ayoN}nOd-&Wx<?Q%"
    b"w@0^ISW1P4$=QAJ$%@1&wtuUmyCNIhWe(Cy@93Le>hxOxXIa^;JRjf=2m#sRa`(9DZ%h#U-qcQb@>H&0@y<|wg_WD!xj@8(2"
    b"X3LzZ!`~YIky`!fiB8F!os-?Y>)$}{;!>v!>ApWoVd@hd#g18b7ljkN-hqpPArI)`{815x_564J!mW@A>iA-etYLh54e722)"
    b"+625F~V5Q|MnayV%y9g-?9vwCeA-o|J=9`xPDyF*xv@KCxH%_B6aWNG+Za;9w0jXgXqthte*B&U=04K`g8Ly;n>$Alb@KVv-"
    b"91Yed>RbcjPBnkqn1sj%^4s`GlH8M3*qgtQ_cE(R?MXDPztiC%m$pyoK5&t@edWZ1B(vdXw8~TU<TF)#@3=x)>DWqFkV_)nG"
    b"WHKlT~VOK__Hp}uuRpXxtdTmR2)?Yt;k_E*>Zv)el_%kr;|`=!kUmUGt3)-+vFZX3K@{SR7H&#C^medg)IrfxMKr~I~Tn|sF"
    b"H{5qWU*WV8uwjT"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure._moments')
    image, options, mu, observed = reference_case(spec, np, original)
    bound = validate_reference(spec, image, mu, observed, np)
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare(actual, expected, bound, spec, np)


@pytest.mark.parametrize("api", ('inertia_tensor',))
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'inertia_tensor', reference_measure_case,
                          compare_public_result, STANDALONE)


def reference_only(output):
    assert not any(name == "slimcv" or name.startswith("slimcv.") for name in sys.modules)
    output.mkdir()
    np, original, record = original_runtime()
    (output / "runtime.json").write_text(json.dumps(record, indent=2) + "\n")
    counts = collections.Counter()
    bounds = []
    with (output / "journal.jsonl").open("x") as stream:
        for spec in CASES:
            image, options, mu, observed = reference_case(spec, np, original)
            result, error, messages, checks = observed
            row = dict(id=spec["id"], image=result_record(image), supplied_mu=result_record(options.get("mu")),
                       captured_mu=result_record(mu), result=result_record(result),
                       error=error, warnings=messages, checks=checks, declared_route=spec["route"])
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            bound = validate_reference(spec, image, mu, observed, np)
            bounds.append(dict(id=spec["id"], bound=result_record(bound)))
            counts["errors" if error else "returns"] += 1
            if error is None:
                compare(result, result, bound, spec, np)
    (output / "bounds.json").write_text(json.dumps(bounds, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps(dict(status="ORIGINAL_ONLY", cases=len(CASES),
        observations=dict(counts), native_calls=0, native_coverage=0, unassessed=UNASSESSED), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference_only(args.output)
