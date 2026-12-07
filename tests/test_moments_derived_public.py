"""Normalized and Hu moments."""
import argparse
import base64
import csv
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
import warnings
import zlib

import pytest
if __package__:
    from .moments_derived_cases import APIS, STAGES, UNASSESSED, cases, error_limits, fixture
    from .test_moments_public import original_runtime, metadata, snapshot
else:
    from moments_derived_cases import APIS, STAGES, UNASSESSED, cases, error_limits, fixture
    from test_moments_public import original_runtime, metadata, snapshot

CASES=cases()
CYTHON_SOURCE_SHA256="0e55b3a0470b715315128bbfa8d4799571363dd866e42667bb5fdbdb15c700f8"


def runtime():
    np,original,record=original_runtime()
    binary=Path(original._moments_cy.__file__)
    distribution=importlib.metadata.distribution("scikit-image")
    relative=binary.relative_to(Path(distribution.locate_file("")))
    entries=list(csv.reader(distribution.read_text("RECORD").splitlines()))
    entry=next(row for row in entries if row[0]==relative.as_posix())
    algorithm,encoded=entry[1].split("=",1);assert algorithm=="sha256"
    raw=binary.read_bytes();digest=hashlib.sha256(raw).digest()
    assert base64.urlsafe_b64encode(digest).decode().rstrip("=")==encoded and len(raw)==int(entry[2])
    record.update(cython_binary=dict(path=str(binary),sha256=digest.hex(),record=entry),
                  audited_cython_source_sha256=CYTHON_SOURCE_SHA256)
    return np,original,record


def observe(call,image,options,policy,np):
    before=snapshot((image,options),np)
    prior,handler,buffer=np.geterr(),np.geterrcall(),np.getbufsize()
    result,error=None,None
    with np.errstate(**policy):
        selected=np.geterr()
        with warnings.catch_warnings(record=True)as caught:
            warnings.simplefilter("always")
            try:result=call(image,**options)
            except Exception as exc:error=(type(exc).__module__,type(exc).__name__,str(exc))
        inside=np.geterr()==selected and np.geterrcall()is handler and np.getbufsize()==buffer
    checks=dict(state_unchanged=inside and np.geterr()==prior and np.geterrcall()is handler and np.getbufsize()==buffer,
                input_unchanged=snapshot((image,options),np)==before)
    messages=[(type(w.message).__module__,type(w.message).__name__,str(w.message))for w in caught]
    return result,error,messages,checks


def result_record(value):
    if value is None:return None
    info=list(metadata(value));info[3]=None if info[3] is None else dict(info[3])
    return dict(metadata=info,raw_c_zlib_base64=base64.b64encode(zlib.compress(value.tobytes(order="C"))).decode())


def compare(actual,expected,bound,spec,np):
    assert metadata(actual)==metadata(expected)
    if expected.dtype.kind not in "fc":np.testing.assert_array_equal(actual,expected);return
    components=((actual.real,expected.real),(actual.imag,expected.imag))if expected.dtype.kind=="c"else((actual,expected),)
    for a,e in components:
        for mask in (np.isnan,np.isposinf,np.isneginf):np.testing.assert_array_equal(mask(a),mask(e))
        finite=np.isfinite(e);assert np.all(np.abs(a[finite]-e[finite])<=bound[finite]),spec["id"]
        exact=(bound==0)&finite
        np.testing.assert_array_equal(a[exact],e[exact]);np.testing.assert_array_equal(np.signbit(a[exact]),np.signbit(e[exact]))
    if spec["api"]=="moments_normalized":
        visited=np.zeros(expected.shape,dtype=bool)
        for powers in __import__('itertools').product(range(spec["order"]+1),repeat=expected.ndim):
            visited[powers]=True
            if sum(powers)<2:assert np.isnan(actual[powers]) and np.isnan(expected[powers])
        for a,e in components:
            np.testing.assert_array_equal(a[~visited],e[~visited])
            np.testing.assert_array_equal(np.signbit(a[~visited]),np.signbit(e[~visited]))










def test_derived_intake_metadata():
    assert len(CASES)==76 and len({s["id"]for s in CASES})==76
    assert all(s["shape"]!=(3,3)for s in CASES if s["api"]=="moments_hu")
    assert UNASSESSED and all(n>=0 for s in CASES for n in s["shape"])


if __package__:
    from .test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records
else:
    from test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-rk9%W@mJ@n3Yds_=fKQn@AP98$S#?Ez>2UR7jLMakJXkAF{t9BMEiL~ul!lC6PiSB3`YZuAS?00#4)o7H;r#ogciJBC{tZ"
    b"qxnRJyCV@hhJ7-@9#hTa`VT;Za)1YfBkerh>pAe6vN+wV7d8q+r&IKIbK2#7I^fIbH$h-Oq1Y}Nx=!Dj5uh2^D6>v5Xf0cpe"
    b"V2d(W(3`h}eQPM5qz!ETRozh7eB(B}6igV7bbG339<2o=zoNiIV6R_GENARyP%k0%@^q*5F7iz%w2w8|z?r=nam&tTLa}L}?"
    b"^KmM}ufe-l`jW~Wg5B9XZ=?b<3+{2ggg_)Ot51-)UFY#0bRT{R<0xl~QkP|aQ``y(SK@DkQ*Q<y_vLi!A2-di4g;)%+sDP?-"
    b"gIzNGaO#`tAoKopY6cc<L=_~Qc3ZHlde=c2KQp|>{c-Du8vtWa>;4K{ccKDp`{<3SgcQS|VcktrSZiFjjtGyeZ!vHT1?aT}9"
    b"=kaHzL6mNfR&I|s++M$o{m}qoS!W3E(9NDsAH(*jk|{&Zbs<~yj&)^DfuDsDcKzd&K2_l}6+Znc{#?f(8q?5$KJ+G{+Tb;r="
    b"KyMWyy~y2x|!)<WKAC&r`OG-Usv{SD}27f=gE6;kTV@X85)QxG*FGupjXQNXz&wwGQ+Dvkva6qOkXJ=c}Q<rw<pj~Rnb3A>9"
    b"Z9+U*U7F;LrDV0Q^X(hCfBH24WkSiG84EiKN?L4diwnl3wJ1PFg0t0W~l}B3GowpPV5anXfYZ{8(y)x9z*fCz5pV%=R5VpxZ"
    b"!D?6|(ihkt{YaUgwe8*qZOG04Hy?C>FdZXa-t_!K_djbo2bB!$oPF(;#xmw@ncP&!QbdwdF??Sj;2e4y}|8fe+!lUm_3&EAb"
    b"$*sH<u;=GA0DG3lGz%;atC(L{(MICk0PDd8Ww0{njtr>&Q7!To5?rD^cVtC{N=cx=`b9>H|(mLSuoLtr%n?kb5WSc}eh@+u;"
    b"Fw_1?;mi-g+Q5ZJk|-CGP?^Q+d-jt50j8-yl2iVL2LF2U(}_8P4A#g9g5y;Tyx>5s3_wA2Q=M9VWq-8wNqg3q*?aP<Q=JmuH"
    b"RMt1AMj}^ms7`*o|MPGRUl(nAc;1{+mm0Ze_0;A)UhYO5+9dS{?P{idh#pri3*>D?=O!!H3n_<UWbUo@fQ3`e5&s)dGzF0r^"
    b"Y2d;TrPo$gjl5k^dz=+0mDl{7QVH!l&5VN1{u4AAw+NX=IE5%EghS6~`Qh4tX)F7e$f;%jxst38hM)e;nH-!4moeI^<f}U1&"
    b"`OPj1_<Qpw%(g#DA<_TxjpSE=rveze^EVhqdlv68-Oe9~JbEYjz<{Y14c@I1c!9Q*ATcf^=a9*!@sCk*{&k0bL>4Ez%#{dub"
    b"PDNGlu%JF6X34gdq)fyl66GOk}cJ=s%esbuiUMCO1G^b#Y?m@nT97epY@#RIaq2F`hUypC-Cx?Er;>+{+hJJGBr#`M{m>v9s"
    b"qZ(MkNFd8@x{OCp2>yW@z!}aY;v6N@WwY(Fpk><YBr)&?+6Z0|abn=C$r{1)vfQ{#w{5R6`?HLAi@5;??}TDg#E__SlC<a>@"
    b"e?!c&#*rQ>KQO<D26^2J{hmS%vbWCz;qds<z>i%f22WQPksW!7|TSUE@E(l!IWbbn8(Nw{|d+X*OFh^pTkt%vZXIw`Blrh1-"
    b"@&@qtrhPCgZ^}c|i|DdL(C5<MiSvB=lbg^!4Od>L2I*W%8c<N_?uqCz|?lTz(}!UEwqE{pC?_1CZS`?xoR^yD9$|pVBW{`qz"
    b"<Py$w*})2^{t(UV_+PgVF#M_*d<EAi<HpJi{qEwPmM5&XBdfes^p)<%%?l*O35j#;Cpv8?QDbmaaT9h;RQZ>m|LrtR}akkOi"
    b"%kgQ|O$VRNpU0#iMGDXyXTj9s{=z+WxS|yP!N)YWvd`2Co4}-x;e~JACAMxo5pB2|lr)&O;n*T86pJ>q6lOMY6l!({hIa4@Z"
    b"&&KwKA0KZ^er11M^|uXunIpfvk!Qk)?;7$b^^aBhkT*ul@hhY!aIgk_vyL9~lH>HX<X7sSvi*(GIr6hG<)3NruO~lFMtlzOm"
    b"HGwzy7rNm%eaD^s5%oJ$0U5hKUwpyp?`Damp6X7AMts52(Kr<lK(FIFEirv9eruZuhdUh;RCZQ|1C*=H_4}pLd40=N6Q#Yx3"
    b"<LzTic3Dbj=7OIfn`v>aG7sM;9;RAw2KODGK`+D>S)%%n4$W#%mXp;z5}apCO0vO8neR`%CN(v~+P(d?sFhE5GDFhv`uRDX0"
    b"A74f=ZWQ()1vfTboXOkx5fV|xw9`PY(P*<V%oOhaFK@~e+-#3CfPhCE9B!=y3PM`6nGOQc5=tE2VKMo3yW_}7tNseg+1kHYl"
    b"iSK_mB%0J!UUr&CTjrd$X`cmkZhb!1eb<_tZHf3zoGM~P1Q~pUlrC+!7uP49isE>jXpL2)sdh#pzZ)4W?5ufkqOG|#Ge!2=D"
    b"u(v;Yw3N3^^25`&hj@FpdNP>g-~8R(e~o|MY}T8bR<o}sw!>!IMT1^Dzh2*uYYYGNbUblLho7B}_y7G;6m!z?#ijg&It}YD5"
    b"BKq3lhrFQ%~So)4zZ|5kksRZU=pw-eF%Y2>+^(SD5pN2v;$MX+ri;L9L|w^2agW$JoUjTi`gMQXUr4bho9-g05xW~T6*;Rju"
    b"MR_f{{q4k1FBR#&Oaz+;ZVVN(oHzUL#%?eAn?y2@EJsATd&j|IhRZffEMOXOKRR5t#N!a#Yk}oeK=dv<JzAr6<6@YA$n<7ce"
    b"TXQV@b7L%~O2Bnixqtr8rE7v~ZnvM^P08KxsscrNDm1gK)h2W7SP@&xz=eSq{uW(AEYvdneIu?j*Pr@6K%AL5BdDMzhzno{T"
    b"c@C_qOYms|8j0`69VW<=xs!k-RK+Gk`infhM9fl^k%;(Qly#QsVbOThK^fE(hP4#e*G-$_lP9>2;Jb6Q-k<n-G;q$tTCDdz6"
    b"xmUz<o~#r>5i2m+!U)h`beE+?Ur7%Jlu3IkTogJ|jT!fpK3CD_kv_C?jO0CNVR?Rs5fwxm)I3F^1ablT3;sdHKS2H&#;74Qa"
    b"e=4_M}0>pBrwm^$_0+}fwPGQhEy~3K<MFwC9v~S4(X3xcw*25NJ^Ue#8C{vSkBNgy*!_OW`HpaxP{{e-3IbYVItvewo33*{<"
    b"(^O0r?le2#7RDlpXr#1Sv0JW7Lije_&YG-g#p}ew)$YcogLf6GOtBvyS@@ze_jU&+Fn%(P+>|Q^}c#n7oR71{vlOP#zr$WC|"
    b"}Jyg(8YNeT&CN7;v8(wC4vhu)qh<tb`ZavYS2XcjonN}B*UK8)64if9$ZdAAQAeK@B|qZ&n**p$8;pvasUdN7K+ly~4L>X{u"
    b"1*!leV-hO_)32}2v=D(`8ln-eAOZmBSy`A;b^IufGbnL~+vVZo|TYtUVv54d?te;)}HT6qdzdF+!%zaILvHo`GI|}>)dmr7`"
    b")aRC&uc<HApRNB2msIr5ik*8&Meovwb1$jro#i?Al8V@&zdpO?D}15CmnwXzb9>cAE~%J%l4I^A72Qi8&b_3fv$K2dB^6~on"
    b"ByluOvO)E;R_YMRN;#!+$XlP{!>E#r7V;GQhu_@|K5FDe|@_B%W`MitIT1!v+d`)vu!Yk$EWzPSj1uxi$&}$ViW%vH;?gjqd"
    b"+C3UIRB;uwzDnW2Xr-JuY{~p<XZ|Gr%MI+1Oa_=j9=M{Byo{Wq->7AL!T{k+`~1ltL#mUzn3H8}rNyEvP-uC}KXuk}&u7GHH"
    b"`cBKb<25g(VQz@HjfNguIOCC%@wm-raz!}p$g8g;OWD_SXiHsTT=w<o+a{635#uEL#LjW+S8!X|XuZSn4Zi{Tz1!A*PdVBe0"
    b"KVv5Mx+E!P=hW5jep*`G}T)yCLfH(A$LqBQWCX-kuil1_#_!6I7a8GUtpBAfFtYQqGTv)H}zb#g=SjA!$w~r4F?pB{~-Rkaf"
    b"{j^y>+`;+VPxbdq+?jWz*H>#;a^9=mx~8wQ9h7F$?>gH-1jOVeA4&xM@z$S<?GMG~-!Xn{yG5ABi?nlJ^efuyYJ0|Ywu9o#J"
    b"JM}uI|wt)Si&df{k>lB><Km-_w6=uw)la?4=jG*qx*qNd^2V71B)M6{J;<D2UhX3d%F8){2p!qF6;*2!fpUMZUAPw0qD2^Sl"
    b"qzk2HvL|_;=i_&vyZd9IwxH0X=xL;gcU5{`+tNOZlP8OD-UOd3gGE^cI|b%g5i=o2MmjSn`G?VEC{B!*Eea_7{Kq_Rw?}7m6"
    b"uNI$EC{Q*_|Xho63E_)AQ&l#6?b{i?$47x(yhz7KHK*6O)Fz>?$eteJOFjqlKBs*8ut^#RTtho=eu0ewI**Ex3n#Vu820LSp"
    b"zQ}7k-eWQJKHS75o&vf`vy<i9L)(8BkYYXYZxqrIw+Co~^7MAkP<ACzi_Uki%^RB{K;4hZHlq*~Q-6}1)|C0MJmjB@_{}KOj"
    b"f1$*G*-%_I6qoXYIe>e&`FyFBzjMoSiSFV6mU8U~;5YXWpHB%KIZpr%eZ|ox{X+@6d$qP-{ynxC8UN+rY3r13*Q<l;6~rg;;"
    b"_HFCJy<jR9-r^(aeO}P1@G#0Klj}K<$i_Xj0Amn#ro~*@NJB(jH#+86<skZh;s9TkvMs;P>`6ax-aW7f~xvYHd9!PhNnVOTl"
    b"D22f&3kn=f!wWAmz{9@9UH#z`7pMgXge6B;ZA2M3jdFSc-gnF2Lm1N<)J$(-(R~!I!<}QMwz){#)*H`&$#Phf@Z0R~PhPd}8"
    b";4=C+j<JO)mwAQ}ku#3mjop^(27hdA<=abw8Wi;&>*_^jvA8lgCV@hUMCPh^gHWdQrL<avgtMO5C2Xkvce7~kQG3LjqXcdMt"
    b"v*SKn~(8(bqMieXSf~Zv0eOb?3nf9L^(#l*B<Oo+{#TAjtQBtz~CTGDF;m4a82d>1DE3Wv4>A;mrTc#grYcqvZC$(r*XPtU|"
    b"(u^O!@Uv#h_OlzdXq(RwnGzh<ClIR-KhkNPo5SZ*rnEjTwiwZiA6)wAtl3{yxVYYzSd%ZVTe$NQcZN&MPGwN6j;jQF4ukSXa"
    b"BBwnV+`_@I|g$OgCNVd$DrMXR;|cwQK0g2qn|jotuCx7Y^BO|UuwH#LWg?ub%p8v=N0Dri*K%3^svT+;qf>_Of_JP_hGD??P"
    b"Yl7b1Q7&Yo!Lk>3B2|Nq6N@L`J+34Tgvjfls3^HiX)ceX$wQZ+*2G(PO9!bZfkTiB8nAU;r^_oB`|G_L^9T`H~^nGh`FfeT1"
    b"hN-kvA^-SA}n<lY5G-i?;DPA}>=SevWa@m5Q5ckc5Vy=<2y^*1uU!;$27!je^Vn_F-zi1)8j6xLaIpf4{x)P<7l@8_Yn^A;W"
    b"sP`<G6&^Y?1FMROtl=?f-k;ZYT18$I+hn2|u!%gpm8*5AtF+lsh#gbH%n9e)?@EVpB)&@BZxDrc#->g@kZ#QoBkAq#Tfnkq%"
    b"AFG>6SC=R{H=U?c9pB37MD6{wztv@(`pAx_(yWYU<8Gpc(R<|&^p0O3#&}lZ#2fajqSB-s-;Ps=3&nFuXvoj&-NrmYBjfJ2m"
    b"!{wRCCB}DtIvPU(Qa!aaPn%>jDF*>rrY1$X0@DcTFy2tJG38W2YNqaJv)qL-um@_{|Cs_Wp)"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure._moments')
    image, options, _ = fixture(spec, np)
    observed = observe(getattr(original, spec['api']), image, options, spec['policy'], np)
    with np.errstate(all='ignore'):
        bound = None if observed[1] else error_limits(spec, image, observed[0], np)
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare(actual, expected, bound, spec, np)


@pytest.mark.parametrize("api", APIS)
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'moments_derived', reference_measure_case,
                          compare_public_result, STANDALONE)


def reference_only(output):
    assert not any(n=="slimcv"or n.startswith("slimcv.")for n in sys.modules)
    output.mkdir();np,original,record=runtime();(output/"runtime.json").write_text(json.dumps(record,indent=2)+"\n")
    returns=0;errors=0
    with(output/"journal.jsonl").open("x")as stream:
        for spec in CASES:
            image,options,_=fixture(spec,np)
            with(output/"phase.json").open("w")as phase:json.dump(dict(id=spec["id"],phase="before-original"),phase)
            result,error,messages,checks=observe(getattr(original,spec["api"]),image,options,spec["policy"],np)
            row=dict(id=spec["id"],api=spec["api"],input=result_record(image),result=result_record(result),error=error,warnings=messages,checks=checks)
            stream.write(json.dumps(row,allow_nan=False)+"\n");stream.flush()
            assert all(checks.values())
            if error:errors+=1
            else:
                returns+=1
                with np.errstate(all="ignore"):bound=error_limits(spec,image,result,np)
                assert np.all(np.isfinite(bound[np.isfinite(result)]))and np.all(bound>=0)
    (output/"summary.json").write_text(json.dumps(dict(status="ORIGINAL_ONLY",cases=76,returns=returns,errors=errors,native_coverage=0,unassessed=UNASSESSED),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--reference-only",action="store_true",required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();reference_only(args.output)
