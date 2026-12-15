"""Line sampling coordinates, spline interpolation and reducers."""
import argparse
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sys
import pytest
if __package__:
    from . import spline_reference
    from .profile_line_cases import API,STAGES,UNASSESSED,cases,fixture
    from .test_moments_public import original_runtime,metadata
    from .test_moments_derived_public import observe,result_record
else:
    import spline_reference
    from profile_line_cases import API,STAGES,UNASSESSED,cases,fixture
    from test_moments_public import original_runtime,metadata
    from test_moments_derived_public import observe,result_record
CASES=cases()
PRIMARY_SOURCE_PINS={'profile.py': {'url': 'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.26.0/src/skimage/measure/profile.py', 'sha256': 'fabf6c23d892b2ee7bcda14ab46734ac4e7ec755b96603ff5e5791fdb012d1dd'}, '1.15.3-ni_interpolation.c': {'url': 'https://raw.githubusercontent.com/scipy/scipy/v1.15.3/scipy/ndimage/src/ni_interpolation.c', 'sha256': '5ec01d71453bc7771a18c9f7032d08071ba89d0cd187398b5dd1049e66da9876'}, '1.15.3-ni_splines.c': {'url': 'https://raw.githubusercontent.com/scipy/scipy/v1.15.3/scipy/ndimage/src/ni_splines.c', 'sha256': '7c49045c917d827dd2c9204ffb108c244307530b0f70daa00ba85a14f1c2b65b'}, '1.15.3-_interpolation.py': {'url': 'https://raw.githubusercontent.com/scipy/scipy/v1.15.3/scipy/ndimage/_interpolation.py', 'sha256': '6656f865125b4ceadfdb575e74edbc1874d70342a1f613020d605d1af45b728e'}, '1.18.1-ni_interpolation.c': {'url': 'https://raw.githubusercontent.com/scipy/scipy/v1.18.1/scipy/ndimage/src/ni_interpolation.c', 'sha256': 'b8050f0ac53f0762a9370493dd08d5e6ef9005cdbb6a01a560304d3b895acb53'}, '1.18.1-ni_splines.c': {'url': 'https://raw.githubusercontent.com/scipy/scipy/v1.18.1/scipy/ndimage/src/ni_splines.c', 'sha256': '27a0f47f2129ce9a39e5017ecc8f02da37592e393b60cf9535f0e2b2a31f6d52'}, '1.18.1-_interpolation.py': {'url': 'https://raw.githubusercontent.com/scipy/scipy/v1.18.1/scipy/ndimage/_interpolation.py', 'sha256': '0e834f3b96ddf80ad96f30ecd3b5499fcfd3e3e049674e29a08c1c4b5dec8190'}, 'utils.py': {'url': 'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.26.0/src/skimage/_shared/utils.py', 'sha256': 'b0a232570c8e990ab76cd6fe6f54a67161a691214dbf6c529656e13a799eb1f1'}}


def runtime():
    np,_,record=original_runtime();original=importlib.import_module('skimage.measure.profile')
    paths={'profile.py':Path(original.__file__),
           'utils.py':Path(importlib.import_module('skimage._shared.utils').__file__),
           record['scipy']+'-_interpolation.py':Path(importlib.import_module('scipy.ndimage._interpolation').__file__)}
    for name,path in paths.items():
        raw=path.read_bytes();assert hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()==PRIMARY_SOURCE_PINS[name]['sha256'],name
    record.update(profile_primary_source_pins=PRIMARY_SOURCE_PINS,
                  actual_source_raw_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest()for name,path in paths.items()},
                  sample_policy='EXACT raw pre-mutation flip snapshots and public words/metadata; no fitted tolerance')
    return np,original,record


def encode(value,np):
    if isinstance(value,(np.ndarray,np.generic)):return result_record(value)
    if isinstance(value,dict):return {k:encode(v,np)for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [encode(v,np)for v in value]
    if value is None or isinstance(value,(str,int,float,bool)):return value
    return 'callable:'+getattr(value,'__name__',repr(value))


def captured_call(call,image,options,policy,np):
    captured={};prior=sys.getprofile();flip_code=inspect.unwrap(np.flip).__code__
    def profile(frame,event,arg):
        if event=='return'and frame.f_code is flip_code:
            # Encode immediately, never retain the live pre-reducer array.
            captured['pixels']=encode(arg,np)
    sys.setprofile(profile)
    try:observed=observe(call,image,options,policy,np)
    finally:sys.setprofile(prior)
    return captured,observed


def validate(spec,captured,observed,np):
    result,error,_,checks=observed
    assert checks==dict(state_unchanged=True,input_unchanged=True),spec['id']
    assert (error is not None)==spec['error'],(spec['id'],error)
    if not spec['error']:assert type(result)is np.ndarray
    if captured:
        info=captured['pixels']['metadata'];assert len(info[4])in(2,3)
        assert info[4][0]>0 and info[4][1]>=0
    if spec['route']=='native':assert 'pixels'in captured,spec['id']


if __package__:
    from .test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records
else:
    from test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-rmR%Z?kl6$apU>2){2`(=<#7Rfe15M*P_f>&FBEIDemJx-8!&womNk*Z~PvdPRCe*t!ZU8NHF@sK<${p;q#{;>Jyes?U}o"
    b"1fn89=6-tcQ=2S>E`xb`uX-oogGuzsV)w8SxlE@y}GX5s=U6xU6u_#fAjOL)Co1|oAQ3YyR4-{Ewz2DX2Ro2EyV_>AHRM%TX"
    b"p)o9;dQ*r}KFHyTbh*N6e4+yHmM$r{o;;>F+T){ZgI7_&g5x;|~8HH|;fET;Z8;**F_lja^}^u}xWFuW(H}$GU&0pEkdYSG8"
    b"KOtTV&vl1rLi`lz%RO!38-){S;bhhdW$rX)9waj06FZf4ZE2kE2kY@WrIGKvD~+5K~xi#|@uSf@tOEq2{~L^aL%{bd?3gl1D"
    b"uHqMcqFudGfl|0XmXu64}wCs(?{q^a7=S;n5cKJ9y?KivQ-Iq;2eo(KPzm90s_~p~>L)q=d_THX8ZC^#2z7@VPV>Z)iIa@h*"
    b"L=Mg=r-WWv&ie6;5Y|mutH$Z9AI}Eoq;s0!!C#s}?8#Z<98-)cp3eI53?>aMqy6b@9?uqMheNy5**u;lhI<ZP+tb-Ro-NKM<"
    b"|5bS>>kfDCTgoyuFKgyo;}W9_ioMU>>khFoR5VkIDLXMuh{kNTHdVZg7W?H`u<m+AFJ!D;bzvu&Ajpad>&WZa(F-P4r6XdJH"
    b"DDGbvC%CgjCI_Wu#&>qH@Gyp8jGns%%3CxNKdwLHE^ljKYpO=NeiyElX?Ka9&5>qw5;srmQ(VTRvl!`_Hc9c{2}%2TePsgq@"
    b"o8vfSF`{nlMR@8UYX4}E-5pLKnm`A&P#-eNC3*5#2`K4JB|eEEH?T-K-S%lewR^3f}wwDMV%*Y|(-dGmFB*7f~vd+0+S`p}0"
    b"y^q~)Z=tCd+(1$+sp$~oNLm&Fkhd%V74}IuEANtUTKJ=jvedt3U`p}0y^q~)Z=tCd+(1$+sp$~oNLm&Fkhd%V74}IuEANtUT"
    b"KJ=jvedt3U`p}0y^q~)Z=tCd+(1$+sp$~oNLm&Fkhd%V74}IuEANtUTKJ=jvedt3U`p}0y^q~)Z=tCd+(1$+sp$~oNLm&Fkh"
    b"d%V74}IuEANtUTKJ=jvedt3U`p}0y^q~)Z=tCd+(1$+sp$~oNLm&Fkhd%V74}IuEANtUTKJ=jvedt3U`p}0y^q~)Z=tCd+(1"
    b"$+sp$~oNLm&Fkhd%V74}IuEANtUTKJ=jvedt3U`p}0y^q~)Z=tCd+(1$+sp$~oNLm&Fkhd%V74}IuEANtUTKJ=jvedt3U`p}"
    b"0y^q~)Z=tCd+(1$+sp$~oNLm&Fkhd%V74}IuEANtUTKJ=jvedt3U`p}0y^q~)Z=tCd+(1$+sp$~oNLm&Fkhd%V74}IuEANtU"
    b"TKJ=jvedt3U`p}0y^q~)Z=tCd+(1$+sp$~oNLm&Fkhd%V74}IuEANtUTKJ=jvedt3U`p}0y^q~)Z=tCd+(1$+sp$~oNLm&Fk"
    b"hd%V74}IuEANtUTKJ=jvedt3U`p}0y^q~)Z=tCd+(1$+sp$~oNLm&Fkhd%V74}IuEANtUTKJ=jvedt3U`p}0y^q~)Z=tCd+("
    b"1$+sp$~oNLm&Fkhd%V74}IuEANtUTKJ=jvedt3U`p}0y^q~)Z=tCd+(1$+sp$~oNLm&Fkhd%V74}IuEANtUTKJ=jvedt3U`p"
    b"}0y^q~)Z=tCd+(1$+sp$~oNLm&Fkhd%V74}IuEANtUTKJ=jvedt3U`p}0y^q~)Z=tCd+(1$+sp$~oNLm&Fkhd%V74}IwK!~5"
    b"L)e7k$tZhyYL*&q5in46#8N%{8O%^zmExqYWKE@gbq_*Qh#!9-NDPi?XZ!Hy&kRXOUQdeAuygNIhHORjaMY>ia1c<+LpvCNv"
    b"~dQ@H~uX}B%igPNt(7hgQ2GfiM%0%<4nI;rvj8h?o=9F)vT5W<;F3na)u(&lzIb=UdFi`ZU=c`89tBsn@6<e(uIt*!4P^S7^"
    b"qmD@}a=rw#HzysZRN7kOjj1N1)zYZoN_E<skyDcE_?Jd%Eh`nIQNuw+xfxMyX@o-W#+=MR2TD1)s-jNad%ZNu+F`>~wVGt49"
    b"J6Y%tJ3T2R~qH6HY&w1lQmP@uB1^eg+8J)Db=J4$`e90qU?)Q+S}qIx-w2w1C3I8S{2ZXr3blQnvT_|?z@`ODCNt@Rkv)>6X"
    b"2g+#X5%0CAFoIadw;GQu~xjJ3m5+bF>kcM)qWTi>XAdi<DQ5^4A;Hb;{a?62P4xReMxnPUWMOMxh42j?%)gW(hwRb#J&I_R="
    b"T}uAzE0-OlB@uHHspyY77nH>K><u6Y;z(x^7Io@GSq(ep;e5WY)?RAzJ1C_h~by*V_*N+XQISk4#<-mA+-_2bu1<F4-a+p7)"
    b"pXGiyT{;y^A#&LfC_%A;H*7v<MOqz7JbeTrWZvI}j593dV!~Ssd-0IElsKeD}pMRxzU6j?TEdI4TA2KJNm*xJ8vUy$p-t*-9"
    b"*X4En*8TaRY^SvPuMfN9=HpAdx8>{p;duAw^G3U;MvoaYCU``0N=iB1FyJvq=!8jgBIsg@QAMYV#He@L;lO_yvxV2zX%lm?D"
    b"A!giCO(bf+O2W=rE-s7e;A*~;eK3|*FHGRHoX*IWhBX$J{?l-H5CjBd@p8hl#P#=^X#Ztk(P-Xm47;xIj&`leoRlkxTQSD^C"
    b"8k0R(ecTQnJg$uVx)uO&?<mGSals&xhQv-C6zAx%^|}#;$M5?rPgg!UE&K+Q%~W=(A&qs&V$+sLQaJiv}DOW|6U~yIQqP=Ig"
    b"UV%Eq19n3df!f1lZ+j0x<eZQ)AW9(HBBdA}R|*N&gk_q*-a9~1fGIF??H<ySKPxbFkPb358`4Q!URZdN=Pt!-7CCUa2(xIqT"
    b"hmbuX;H?jEi6eXDhkgZX2$5xSd;7_JzkKD7AW`=IE*3A}?>L}}$e6&3uY5|Qscb&b@p)YHnsj6ozWZKPT#P;W-cDbHaL2?kV"
    b"sH1-n0JiCYNfXHz=1zOw!C^_o3MwE~tO@y3lo{ddIy$H-t?Dd2=el&LpVfJzlAh+2aP*4S1fP+rEeT70x{gke06@-&6r+Ufm"
    b"Mre&NJ|2=qW`#AChKeRXmQJu2BFF#WvUK7%r?|4G8ZC55yQ&G)|b>N^?)@WiIo~bLfiMMk!b|$5PJHzFF%pzAZycTO_u95A;"
    b"ZBywF4<4GJcutJ=zx?=I$i<G1}l#a!AIPo<mOPT1qWDC)Y3J!z=mSD2H)>J?PID+^H_}5-Dq}3njWbClXbQEDj-FeQObmh{`"
    b"`+&};h?^ru<#{Lt;~@`}FgclXD#d)prAzFL<N?U=$6HYXALm8Np)(Po`HW~$-r94TitqH@@z>Ga#TN42ZRz6YDVz9jFZV#|g"
    b"=E*UGAY>>UiUTI*1q_O2xZ~3gtEBh~p^69F3Q7K?(`8aHm;nr-*1G}u0jgfj|`+?~PI}*T|BEvQ3JPTH$z6`H{O_rHhcPe&_"
    b"_P6hjJwNuvSfN~BR%V~DSyI!^sItWTM8fGCHueUi05M!EW?6$T@sbEQ*_e9ckXTskq3tT>=c|~1f7o;e{;wGLO9wFe|L@Vi+"
    b"wbOPw>e@1{;|BjvJJeo>lHV}`BoVl?{1Y3Y9Qrzm*4;Dek5hllvJ@48I_mhDdg~c=;h^?AFhw6ZCW;h(>oKq)fimME1h<Bh^"
    b"KC4W~}#hATL(SYrm0gpAIhaVhs!G%a+|qaH9uecQMT+O|&B-*0LTQeYo1<Bdbv<p4Df0r6gIPPNT)8e{#sr$FlD+wdc~1a;h"
    b"dT3p<8QE9haF5#+V-*|EfLsJ*(P9kP}st<BgkS3hb&yhzzxuHeoUBmfiHO|$aaH@36-;QNAo@f5#Q&+0GnWX?QS8G^j_Z6=k"
    b"Z!_WrpG3W7f82zCkUEA-z6+0Gt5$r&0L8>dSv@c$l6xqXRj}2ls&dM%Htz&177aNVSk8~3|9+gV7M&<&>&hI>S?jJs0eR)tv"
    b"%@J!*!0e7{suvcWt*oHfFXudFwIy3Ld|(bnmt&3Us52^lcG%@NiGhuGZ3#rSUUs~cYbe+)^sW=6WN(apN(fm;JI3<;_38V2c"
    b"FW5PRk7;JTH>6#(y))^m#Yn1kBGM-dL5zbh+9Y0I)c^_@>Y+pd+>FS{o`=_#%P}i{icO38+qY?L6ZZ9F@iWr^dl0{X;_P${8"
    b")pwX)|P-Hr237OZ1wljmKIYypmUh-XVVT4A@=E=K)YW_VA;Czscx{J<Qm!@Fw}Z4^^3rCiyv(%mzInJV!Ns33a4tP6uQLz2+"
    b"n@K;%u+$aS3F<jP9gv8YC*G`UPHxZe7T%&z$4+Ol^<B4KrK4V!-Xd`d-rE(o@@pu{%Y8Is2GKgR5K*4|r+$U>?y%V<q#f%XN"
    b"%GRyNyZpdulQCyMFC!>4Q0r^eqQeU6F8^}@|9yf=b&0|vPm|VR4JmTaLDRuN}XiNPt*;RzCLkBPAQKnqZ5k0RE3&`3OdLMxj"
    b"l+11hfoLo;(^P^yZw%X=s|F!e#1A{=R<pzAUaAbgkkP7`heJx@<rkdM%M3xG<Co_l+qDkC9nfFt>Pm4}e%ajrm?OUK``0^p="
    b"|8T$H#)UZV~pa-7=*#;-(efSl*8`F?7c(TEI)+2`lV*+&AaX9{`j0F-~91-JZ$R2aedeFD_3~^E7$4jX7{;lvD1+~&$qv6H{"
    b"O@y<}<7}{rKTq&zjqPIlkQTH-z2lj{6V$!}0F^(7yGEUD?TRB%k)1W!L+SD$k31{_=So@YP=)Z~OOu01i&t9{"
)


def _reflect_mean_profile(image, *, src, dst, linewidth, order, mode='reflect'):
    """Bitwise oracle for the 2D float64 mean profiles on SciPy < 1.18."""
    from math import prod
    import numpy as np
    from scipy.ndimage import map_coordinates
    from skimage.measure.profile import _line_profile_coordinates

    # A wrapped period rounds differently, and frozen profiles bake in the
    # recording platform's coordinates. Use the pinned 1.18.1 ni_splines.c
    # operation order, filtering all lines of each axis together.
    poles = {
        2: (-0.1715728752538099024,),
        3: (-0.2679491924311227065,),
        4: (-0.3613412259002201771, -0.01372542929733912136),
        5: (-0.4305753470999737919, -0.04309628820326465382),
    }[order]
    gain = prod((1 - z) * (1 - 1 / z) for z in poles)
    coefficients = image.copy()
    for lines in (coefficients, coefficients.T):
        lines *= gain
        n = len(lines)
        for z in poles:
            zn = z ** n
            total = lines[0] + zn * lines[-1]
            power = z
            for i in range(1, n):
                total += power * (lines[i] + zn * lines[-1 - i])
                power *= z
            lines[0] += total * z / (1 - zn * zn)
            for i in range(1, n):
                lines[i] += z * lines[i - 1]
            lines[-1] *= z / (z - 1)
            for i in range(n - 2, -1, -1):
                lines[i] = z * (lines[i + 1] - lines[i])

    coords = _line_profile_coordinates(src, dst, linewidth)
    pixels = map_coordinates(coefficients, coords, order=order, mode=mode, prefilter=False)
    return np.mean(np.flip(pixels, axis=1), axis=1)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure.profile')
    image, options, events = fixture(spec, np)
    call = original.profile_line
    if (options.get('order') in (2, 3, 4, 5) and options.get('mode', 'reflect') == 'reflect'
            and spline_reference.legacy_reflect()):
        call = _reflect_mean_profile
    captured, observed = captured_call(call, image, options, spec['policy'], np)
    validate(spec, captured, observed, np)
    bound = None
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    assert encode(actual, np) == encode(expected, np)


@pytest.mark.parametrize("api", ('profile_line',))
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'profile_line', reference_measure_case,
                          compare_public_result, STANDALONE)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reference-only',action='store_true');parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();assert args.reference_only and sys.flags.optimize==0
    assert not any(n=='slimcv'or n.startswith('slimcv.')for n in sys.modules)
    args.output.mkdir();np,original,record=runtime();(args.output/'runtime.json').write_text(json.dumps(record,indent=2)+'\n')
    rows=[]
    with(args.output/'journal.jsonl').open('x')as journal:
        for spec in CASES:
            image,options,events=fixture(spec,np);before=encode((image,options),np)
            captured,observed=captured_call(original.profile_line,image,options,spec['policy'],np)
            result,error,messages,checks=observed
            raw=dict(id=spec['id'],spec=spec,input_before=before,input_after=encode((image,options),np),
                pre_reducer=captured,result=encode(result,np),error=error,warnings=messages,checks=checks,events=events)
            journal.write(json.dumps(raw)+'\n');journal.flush();validate(spec,captured,observed,np)
            rows.append(dict(id=spec['id'],error=error,warnings=messages))
    assert not any(n=='slimcv'or n.startswith('slimcv.')for n in sys.modules)
    (args.output/'summary.json').write_text(json.dumps(dict(cases=len(rows),returns=sum(r['error']is None for r in rows),
        errors=sum(r['error']is not None for r in rows),native_calls=0,rows=rows),indent=2)+'\n')
    print('original-only',len(rows),'PASS',flush=True)


if __name__=='__main__':main()

def _coordinate_reference(src, dst, linewidth):
    import numpy as np
    src_row, src_col = src = np.asarray(src, dtype=float)
    dst_row, dst_col = dst = np.asarray(dst, dtype=float)
    dy, dx = dst - src
    theta = np.arctan2(dy, dx)
    length = int(np.ceil(np.hypot(dy, dx) + 1))
    cols = np.linspace(src_col, dst_col, length)
    rows = np.linspace(src_row, dst_row, length)
    cw = (linewidth-1)*np.sin(-theta)/2
    rw = (linewidth-1)*np.cos(theta)/2
    return np.stack([np.stack([np.linspace(c-r, c+r, linewidth) for c in centers])
                     for centers, r in ((rows, rw), (cols, cw))])


if __package__:
    from .profile_coordinates_cases import cases as coordinate_cases, fixture as coordinate_fixture
else:
    from profile_coordinates_cases import cases as coordinate_cases, fixture as coordinate_fixture


@pytest.mark.parametrize('spec', coordinate_cases(), ids=lambda s: s['id'])
def test_native_profile_coordinates(spec):
    import importlib.util
    import warnings
    import numpy as np
    from slimcv import measure

    def run(function):
        args, events, policy = coordinate_fixture(spec, np)
        handler = lambda message, flags: events.append((message, flags))
        with np.errstate(**policy, call=handler), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                value = function(*args)
            except (ValueError, TypeError, ArithmeticError, RuntimeError) as exc:
                return None, type(exc), events, [type(w.message) for w in caught]
        return value, None, events, [type(w.message) for w in caught]

    if importlib.util.find_spec('skimage'):
        from skimage.measure.profile import _line_profile_coordinates as reference
    else:
        reference = _coordinate_reference
    expected = run(reference)
    actual = run(measure._line_profile_coordinates)
    assert actual[1:] == expected[1:]
    if actual[1] is None:
        np.testing.assert_array_equal(actual[0].view(np.uint64), expected[0].view(np.uint64))


@pytest.mark.parametrize('order', range(6))
@pytest.mark.parametrize('mode', ['reflect', 'nearest', 'mirror', 'constant', 'wrap'])
def test_complex_profile_splines(order, mode):
    import importlib.util
    import numpy as np
    from slimcv import measure
    a = np.arange(42).reshape(6, 7) % 13
    image = a*a + 1j*(a+3)
    options = dict(src=(-4.6,-4.), dst=(7.31,9.75), linewidth=3,
                   order=order, mode=mode, reduce_func=None)
    result = measure.profile_line(image, **options, cval=-3+2j)
    real = measure.profile_line(image.real, **options, cval=-3)
    imag = measure.profile_line(image.imag, **options, cval=2)
    np.testing.assert_array_equal(result, real + 1j*imag)
    if importlib.util.find_spec('skimage'):
        if mode == 'reflect' and order > 1 and spline_reference.legacy_reflect():
            coords = _coordinate_reference(options['src'], options['dst'], options['linewidth'])
            pixels = spline_reference.map_coordinates(image, coords, order=order, mode=mode, cval=-3+2j)
            expected = np.flip(pixels, axis=1)
        else:
            from skimage.measure import profile_line
            expected = profile_line(image, **options, cval=-3+2j)
        np.testing.assert_allclose(result, expected, atol=1e-11)
