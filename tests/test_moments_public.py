"""Image moments and shared live and standalone reference checks."""
import argparse
import collections
import hashlib
import inspect
import json
from pathlib import Path
import sys
import warnings

import pytest

if __package__:
    from .moments_cases import APIS, UNASSESSED, TrackedSequence, cases, error_limits, fixture, initialized_zeros
else:
    from moments_cases import APIS, UNASSESSED, TrackedSequence, cases, error_limits, fixture, initialized_zeros

CASES = cases()
SOURCE_PINS = {
    "_moments.py": "5caffe9e049832ab87e1c28a63798639f48146f219d13cf91f43a8beace9f257",
    "_moments_analytical.py": "d4eccbf2684a7eac5f293e90e2de16c2917233fd5c80a96ab8c33b8ebe4b27e4",
}


def standalone_records(encoded):
    """Decode the scikit-image 0.26 reference outputs for NumPy-only test runs."""
    import base64
    import zlib
    return json.loads(zlib.decompress(base64.b85decode(encoded)))


def standalone_array(record, np):
    dtype, shape, words = record
    return np.frombuffer(bytes.fromhex(words), dtype=dtype).reshape(shape)


def assert_standalone_result(actual, record, np):
    expected = standalone_array(record[1], np)
    value = np.asarray(actual)
    assert value.shape == expected.shape and value.dtype == expected.dtype
    if expected.dtype.kind not in 'fc':
        np.testing.assert_array_equal(value, expected)
        return
    bound = standalone_array(record[2], np) if record[2] else np.zeros(expected.shape)
    for a, e in ((value.real, expected.real), (value.imag, expected.imag)):
        for mask in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(mask(a), mask(e))
        finite = np.isfinite(e)
        difference = np.abs(a[finite].astype(np.float64) - e[finite].astype(np.float64))
        assert np.all(difference <= np.broadcast_to(bound, e.shape)[finite])
        exact = finite & (bound == 0)
        np.testing.assert_array_equal(np.signbit(a[exact]), np.signbit(e[exact]))


def assert_native_measure_api(name):
    from slimcv import _core, measure
    assert measure is _core.measure and measure.__file__ is None
    function = getattr(measure, name)
    assert function.__module__ == measure.__name__
    assert name in measure.__all__


def exercise_measure_case(spec, workers, fixture, api, reference, compare, frozen):
    import importlib.util
    import numpy as np
    import slimcv

    # Reference and candidate get fresh inputs, including mutable callback state.
    live = importlib.util.find_spec('skimage') is not None
    if live:
        observed, bound = reference(spec, np)
        expected, error = observed[:2]
        expected_error = error[1] if error else None
    else:
        record = frozen[spec['id']]
        expected_error = record[0]
    prior_workers = slimcv.get_num_threads()
    prior_buffer = np.getbufsize()
    try:
        slimcv.set_num_threads(workers)
        inputs = fixture(spec, np)
        image, options = inputs[:2]
        if spec.get('buffer') is not None:
            np.setbufsize(spec['buffer'])
        policy = spec.get('policy', spec.get('errstate', {}))
        with np.errstate(**policy), warnings.catch_warnings(record=True):
            warnings.simplefilter('always')
            function = getattr(slimcv.measure, spec.get('api', api))
            if expected_error:
                with pytest.raises(Exception) as raised:
                    function(image, **options)
                assert type(raised.value).__name__ == expected_error
                return
            actual = function(image, **options)
        if live:
            compare(actual, expected, bound, spec, np)
        else:
            assert_standalone_result(actual, record, np)
        if 'out' in (options.get('func_kwargs') or {}):
            assert actual is options['func_kwargs']['out']
        assert slimcv.get_num_threads() == workers
    finally:
        slimcv.set_num_threads(prior_workers)
        np.setbufsize(prior_buffer)

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-rlK$&OsflHI>>O#(g-4Q;eg1HJ2opv}XB;A4qs7L!OOUv){)zw4YEks0nDkui|0dPOlJ3l;RZle?SwvEiDV{hv3#KK$A~K"
    b"7D>C>$@-SKR$&w|MItwUp{<z`?oj$rH40f|7QOF_Kg@mx|p#k?9@&oh_S6hvPQi5`zyB#!UbK&c9_~Sq&l{vtV-86f5%ORe)"
    b"kU#=}Ee==Vo|R+xH0Ha@S>}g(yNrW6tzU2HnTDp4u|lI<}(>O81jJ)9SC<GiNSQTQ1br3$@)s?QovjW}&uQs2vt+=at&(H7<"
    b"QSKgtN}m!7(@-G%RC+nN~XkvcuLqwwoUr~Ap4<k(iiPseQtYC7M<Ft(k|)A1t0G}GC{x&JK<$Ac)bEHl4MhzcQ%bL%nSvE6-"
    b"^hjtLYl`<Z8BHFQ?R8rIRJrA@jVCbsH<ISXr)=6hGK2N%m5A7tfY-T)Pl_JLTLn=f6v4C0|j%N{6568Uo8dAJWR!+N>sI5_a"
    b"Oz-?oq9m?Nvgq#jVEBzLN&b%2h99=;<?eT>_<Q0+Xik3AyW`-(?e}bV*E!GMO;OF*v((dRT+_HJj_vN9JhVwYU&iBDrgm&6W"
    b"z}?jcLRoydO?rJ(Ypy_lEygtNIjnqZBj3q@qAUh7|##M5B(?g;&7bQ1Gn^()H{Kuck2Bx)H@+@j*wd~$ZZznwhMCm1-Z?F+;"
    b"%~3w;*>|klQZE?H1(r3v$N=x!r=?enIZAAa}Zi+-^Z`zaV#9kUK5N?HA+@3v$N=x$}bDVL|S=Aa`1jyDZ3^7UWI~a+d|U>x$"
    b"g^b*aBhRuMLjvkjG_+|o8&)6;PqZ)qpt>!JsUTiQ}Yv*-c#mbO{+ar{zmX=D6m8K1kQjq#*&tKm|+Lg}0DAM`Elw9rp1^tse"
    b"_3q3F&>Xx=%=z;tBTiRX3Wqv}xrERg;7d_VB(r&_+Z{gn@W;D#tqV>vl3@Og{kL7ZEM$ZKjpsM!~k6>boTiOu+6aJ#h<(76z"
    b"dA^^SHRnt1sEV8LKjd&ryDa0kVjkb6b_vlf$Kx$+XJ#9ImIs&HBF*xoL;bp?9nDNXwb18M+m)FfAw+XaySnVhwkavy)b@3nk"
    b"6MbnrQK7Sp5Mf5`CV%3_HFztdYR~9*7>;5F1gO@$&`M%z3LCITYfKaQQOXXfCN1GtrM*Sbg1mw>vyZW<3XPK4%B2fD+JcU$?"
    b"vB2&kLu&mD=4e@B6cU*ZuRL-=6q}q})G;`q`;(z3+e7KX3hpq}`57b?Q6NYqi}c=Y2n??;x7r9rx|jH|A$QzdD@$#`S0Bw}@"
    b"zW_faRm3pKq>bTql2@8SD`1kru8hcFZ3mbMCJvj4E2$}R1b+<ZSX+kcnZQF%AnpTUJ&+GQEP74!HmwZTAcIUa9mJ2QJURk7l"
    b"hwn%=mXJNS8TiQ^`C;F*{K9}0A%=8G*d2VS}=ls|<#ipCuK1}mbi<h^wd$QB>VY9_s+PZxk|H8zb=wa6RxX>;+%<IYcez|>8"
    b"f}Hd|-6hCfg4`v@U4q;t$X$Y5lprTP;749ey?8NIxutDDu=%)-x3rV6ix<<1TiR0i#f$0eEp2lYWuWRUZH#~MVrq9w8{=8Ln"
    b"5Nv)uEH-~Os8*Yr-goEq0gnZTj+uLP`9-8LJzmRO~2Icix&~}?YFe8u!|RSosaYFws^sB<=-6q;>C34mUg5MX!eqp%k2vqgj"
    b">9rPTbN~!7pA+S8i#i6c;a0P`9+BN{bgWhFjWY8NU@y+|n+=FJ4R+Z)rOd7BA-FCBD$6ZaRA@qrIgajbFT&uH4dgB`jV{Z*F"
    b"N<7Z)#PNH?{8Uc8t|-qP+VEM80>Z)xlHZTw3WX7*Ap^KqeFa$dZcsb6l78pQuB`2S=2@YRue>u1GSYs>YKdQOa9UMe7C{EZe"
    b"i$e`P6{l79|?`1Of_G1b~UL6+)p`^yB1y#l<1@^EkQ3^*ryd1gr&+g&v5q#@MFI=F{bAeg7AS_%^7A{z$uwF*+wUK<!64qAl"
    b"YIOYCbSDFYqxE2QR`U3K&<hHAuiaFwTj3pCaMc=>n-t~vd=sVdviS(panl7o##$A|3ptd#xcG@irqGJF30Nj>{oD}ACq3gey"
    b"06XW)^m-j0XemzMv^-w2jkPNzkI}o#Ibr^nvTwUTY;3Zw+f@NLUXc0=_ZQrMKtMKi7M+RA--V)N#I&zd`57kYnvUWCw3r}iC"
    b"wl<TQaRG!{^zUZJ^<1G3U*xiW3vWinl~#Z$Q3~T!&qzK$7U4#lT8}?ExNZ)`h5DkS1-CzrDsoS4Z@1Q`a-&3YF?0$)KU7fHA"
    b"m&sq8A)19dTU%%lM)Xc1#>M{B3RuuiXY!woTE5^SuyRVKx_qhbU@=dNY%xsi&HAAO`EEn?E7${iIkU%eTVgWXXv6I%u<R>pW"
    b"m#n`TmiUHW-!0FoUs0ew}M=Dms=N+inEAF4-3l+gdeWW55Rv)Q|mET7y%1#yc3>B}5?7LI(uTI6=Bm9mL-7JVME+D#G5WS0I"
    b"YL1Am7euc&B6_RWoPPrsxdqYVg6L&I^afpW<f6DBdR`E{QA!V7Bo;)^3!>Kr(Zz!3YC&}Bej^u&1<}=l=;k#<|N2P3JqA>nO"
    b"^LGf%m{PF0Hbq~@vj-Pc|<iOV#lJ>Dt4}^&2Z5eXH;GkcYJ<=9p!wjPMEZ_`7uE@OPivW<r+EfO*UCuue8ax>jlT3B8rrz$5"
    b"dk8^;btL0vN|kF3e}o((`C-)Z6o2)=t?bRjEQ>!PSj-2F}Q?vk`yxr{d`?M9jFacJtBL)MXMKL>A$i{^;UF3z(tQy6)nK`{Z"
    b"1uRp@+zNcjQ#|81Y!BK-<|NKS?1A>u`KjgeI{>i`aR#p{$O9|3R>xC=vlzo3-da5n%}n|BcE8TeX({XjPzvKEGsNjRGMy2k<"
    b"7h?`#701c!|;3GtS1+yCClya%zXI*hm@Gb;ZgFXUHxT|a(mSV)R6b`sqOGd|n<Z5lulp+6=g#uBtlwLPQ-$aYT1Foq#k3Jek"
    b"dL01GS?;l^LSbbGNE4+Bo)7WsbYhUW?~E)n!1mn;RAf5>*nrhacAp?pDpV)P%cv@b(-;{Zz0fkcT=_~(R}2#hnQ*c+)A78}B"
    b"}KF8xTs@(B;-}V38_F9VSE^{D%%^G;v_5$%>cKmx=NTc$R(wuvoK10!;DDCnI>R>(4$&|O1cHyqbHxTl}7X55>V!2z;zw=a_"
    b"!t3BztYSZ{vZe$q`nVgD8UbR8zAJI!%;9%7*hTL_mN@1nDdu2?fYQck{I<;6LbJREA1Xty2z~C+D+J$&|4%+EzE?iUW5E%(o"
    b"-GlJ#Jr0=b;5Bz+)|BuA0?K%9>W#N+UlD&=AoU@$O1P1%E>EkGrKmS`!*HSS-WhA0;lo0v(8Unnh*A_0aJgcar^3kYcF$JRE"
    b"B{&t<DLjS@1)Dx_i)g}#^ngZnk=mB~r6A~mPExj(Q@v3BD!HyREms~K#M*};IdP0F1H-H>TxoT*+S(unUDX0#lPY_fP9DeXY"
    b"aXv6z4qP6jOVkq#7L9Qpx53jb>7POeMRMm}1B@pph@W6Bl{Y*ODi%}*&oI!A32ZnUdIx$U1r!eIAytAy928|}Ft6(oH$?nxa"
    b"v4G$+Om*Xe^eF@j!bG3P>L}NTIT~?fI5t)s4gaq`3Q+K6f7HyyePjT^@*Hq=B6JVU%&`Yt*KD0^<i>_?iai2rG~GUz@awS{Y"
    b"G{xpwb^pLa>)YkJ=xF<UkhNdv1SGNwUOi6hk{JV)2XWDM|Q#+=pbk-ANKRy|0dqb|6V8)lQP|eRv60K1&i03>qZ~-!F3;nQS"
    b"{r0!h|En;PU!l0-)qJV+8OzdlM5+HqQ9<@KE;$vl6MBpJ^eB?<c6M@drk952B4^~MJEEJ?UyOnTLxB?<J`K1veC2RJHKVkb%"
    b"1R<L28B}wqKEf10;@_B<KNjN`i{KcIlNqF8UN$`+9N)nE5lq8UBeUu~xcJe4mAcp!VNh;_!N)iyPLxe<F?3*O<fp)VC&ys}W"
    b"86^pb)<;PKu<ek%@mZ2Y@WUuc66rrkl7#C=Ns>9=gCrrnMoCgQUxOq8sP<8k)WG{4Bnd3OK1vd>NFOCh=X?y3q?7*~#D?5Sk"
    b"_anqlq3<yM@a(c?V}{2pJJ3G8P|`JBxgSVAW4d$-{BxhNS{%XRL;jBNvLd$k_5}7kCJ2?&mc*_OnsCjbRmqAgpQ+8l7P3wSx"
    b"ItT<lkMA+$G6flH4W9U6R}-$!n72Ya#%Ty_<6JZk7w)&A!3P!Mm9*csI@B-NZV$!rOH4ZmRF>-SmrhQ(f?G%Eh~xZ}e`;f3k"
    b"N|FW$`-uIc~5yIFp4?`FMwH!nm07Qc8m!{XhHi+3|F-p#alH`C(X%!_w3FW$|vcsJ|f-Q-)L(Yv{MLkCTw;d!Gb0kxuznuJ)"
    b"qn_=;8#>Kmt7Vl<WyqkIPZsx_iSr+eRUA&uh@ov_|yUFp5nnd5;J0CO&dJjiULM+}*v3NJ-;@wP(cQY^E&AfOw%i`TEi+8gw"
    b"-p#srH$lQWY7(T^s7Z9r*Pu!C#`!;J5@PXg%Eh}W7w@K8yqjwAZkENnSr+eRUA&uo>p5x?^p1|2M8kMTO@iL*QIimhcT+6hO"
    b"|f`4<>K8`i+58k-c7xDH}&G(G|%46O@nxNUtbOVlWWkIn8Jy9cnWT{`=G4x#;^EGpKl$GZyCUwLMO}%R1Le2R6DxmvEls9w>"
    b";LMzIg&(3rABpNqKTjQXwkWq3r{qx-MNYq_%JSJf_o~Q<C9;Muos|xysEWvN-19GyTMaUzvH{%K$*A(3&6{HMr$b1>9sx$pD"
    b"YA#TLqvEFg<UmF(;Ey&h=uhdt_;Qh)e_z7|5DaZ&`7G-Xs_bOY@$$iZionjP6m3M_K%m``r(2rsuS8`mHiEsZLGPdI4g?3h)"
    b"eJ?qfwRL5SSH1F+_X&nAeoNp$eg#cW;(9mNc0iGr|AP9p*DzlkE7<H0`GRZfYJi5^PiXX2#v;Ooh9COA$i$IU*w|5VZwLQKQ"
    b"M@aQn4gqK*puCkQ0>QT1r7uqp!~Nd;+sE4e^S?blK0Lme9wv_#;ahbwkKLTNZd@BL7o3hpTl37F&Lg*W`ig#C&|NR}YZoPVD"
    b"hiIPItR;)dwrqJF~`2uXVd<@mhSI#n!k~eUT%Edw9e`KZcW#BZF;_yOjpdu7%aI4Nv^?>XUKVJK28TcUJi0}P^BWwma@5gj)"
    b"NLygDIP#wVe!VT-d{`(_!D*tFl67=+nE+Tj#Sw+R)rJSt5(^&>=TIIFl_>P~*c`c^u?nU>`GS@f+GGkGE6{7(+nhI^za%90v"
    b"9^?73!_<WAcdzF)RU7;P$v@0WcNSPcgL_H2~H)wN8|H?+C>Vf1a<g#k*y<{9n}%QX+K71&Rv#^dFA1wU@xX}jeaM9p+0I_}%"
    b"s!_;m%cFPr9D;d+Q&^1Wsm+QCORNM01#Wn{f%ua{pKAO*ramLh@bmm<W$k|Ohb^WXGaETue@F1p`XfM6Z^*JUwD`_R{%B(`6"
    b"2mKU$fDgh59~F{)jFGOwSJz8njC7-s9h3ACwjb9O;05bd&G0hEOlQ{v6iRa{W*SDDfvqZB1Y+WTSf19`C5Bo+D*?D%6GLrrm"
    b"}VtZD9r??9qUBXRt+#O!Eczt*a|n)WT;`#WpakS+`z2Bje_Tc6Ke)L<PO9z0{uXT66{c2Vd3sP(4W72`t;#_tEbePQ(DX}GW"
    b")EW!${>*_de3*R<`)oysptl`#tl#VqVMl%lnG;8B+W9Jg^5C(ymO;uV&74DP3se_1UH2d;@Jf4<76&DnzY0ziz)J&n)Fg3Ew"
    b"a8Eak|Y_wL*B&{B>x`R#dWM>*1`=Nq8Op-nk5UQanvhxwo!X@ftPazw<vu|&1zL;C&U%hS7my=S}rak5<xbo>0&KHW+8Lz3>"
    b"X{i8j8ZdXvR@2DWQv{g;eF4;l*KJC^%ZI*og-S5&#g?(D9zER(Z<o3VIjY`b+r1>4T>)iGhgNO)f-$Fg;xl^0*x8v++JtwWf"
    b"`SNU1B<JQNOu(=?RK-rz)M>GcrJvr}Y8NN&NO4ZOQ>&l)n`B5M_k@<rG4<NV`aXTUFTEdf>HXTCQcX|kPQD+9e9z%6rxccJw"
    b"tuqR(HJTM>t#;n)9kcCzlnK+zg@1!#LmfgtVv~3r1g|6DmOj&!(fTY(U5511Up~Pw}9jM-I&915A?S~G9YaVOucf`_D?X~{I"
    b"Y6J{SsoBQrQIMCdIZDHynpnS;kZ@MdTdJc)WN&DZ)1T;eL*$&7hdupv-6pNc3k^^kJA*Kc+fSU5yC~V7JGZ$9E$K-dUBVJNw"
    b"+(=OX*?rP6uLjc+5eE{t#K6+kESWC(AEqrfcpQbP8UT23@2w~#vD_4h$geg2fn`;Wi8d;0R}!xbuGK8UGJteCX(4aY5C%t1`"
    b"$gP5{=F(tQ*q-rnT_F_uv-SOs(+>0s2>vow@zd}seMNEZ7Or=Fk=?h}YFJdY!VoEP!%3cstX%SOq5mR;%Q{kMJ@l3q*_?Uiw"
    b"*T1G1k-bnxF0G0AE;y<Dg)(w_aZ1?>PN}pMBhrf#YUzLTw-zJ1GY}Z)b4ef4<L7t%nw%wf4EQUO@MHTWJ-z=&d-uQF<HL1{X"
    b"HI=$IKMGxN5nG$$F5xSO8pWMZ~d%9y!EpZ@z&2w#Ovc@7b2F2Um=G7b0A*{XUUiM5f#~T+Cyl4=X&wIaBV7Ows)>oLhm}P(a"
    b"o%sTXin`VqUV%m?^z8GmB(oBXmo?+s%5z-LgM#UCTbW?VVrQuUWt{bSfY~HP+b1MC@swX?%lgC3dgyQ?pwJbEjHk#?~q;)=p"
    b"-8xC4kZ2TjV@ZgNo9xQeQ@Rb~t)=_%i{=gS4Y!%|R%d-SbqW+Uu1(kWA7<JO{Wmx&0H5B5G<u#;3>Fo}<sTL62P+B+drwKke"
    b"GxprjbuBenkiprMGtUtr^J2&!6zC(k2YdQN(2iIMd0yE#$s$*n6@X#H`Sq+4!b-*B7QWGANAGPN@KBnri&4r!|E6Mixy;Xlq"
    b"<>~#yN0=Y!<NMDK&?G;-FPD%2`t3%F7UBliw&uNO!Rj4}^XC1Np;waFS-JBd2)D5SjFAnton^7#1bkC+|N7r<tWtP=0He{f5"
    b"ku!;a|04sYvl-^G=~mt^eM(Pr&d>ehJQ0(Uq?@ZE1`!;T%<Z)pSJpSLpT7$k$VvjST{<>Ft7r%`|06%3<DXj=ZZXBUqmU98K"
    b"H*P?KjYFiipun9~R=__c47Kje#XXMlgMtd?kHYOSygr6sLo9j-<&;`mna753?82hm|FLSYOhIxg~vAypTQ&3?#<%VPQ!hmX}"
    b"xG?X~n_8}0V+eSq`y`Dw&*=}v?nolYNiabpZXxs|L+&T4+qeC;PlVI@Z9L{qnmt|)fN$FR6%m*0PD&e?b^ItXkHK%gz=ph6*"
    b"gNf%~Y+ydnx0{}|agDD8U71$M{gMCr8%#{(H+<4VH1RHaZarZ|~HCvoxV&ldK*yccI;k2TU#9JGr1z2F#nMPy=-)G9xf^U!4"
    b"%WviO@^qKMO{o2=l(fl7=8)UuD+KcX)r{Cz07*MFOYRr^o`ooP)mC*<@VJF2+1m8+plw*Sdw-v@>EPb)^Z>|bfON8DdtPCt6"
    b"{T3U1403FTua_!a{A8A4A|<t9+G+!0uigtNDDoHa=(d^WGz|+?j~haLl34;;ijj711m5xC7os66voV$?4w`+C58_mFwGPbWr"
    b"2Wpl+O*rPOkcpS@DItFukHEV<ZG14)W9MoSb7iI0}(ge1^g!p$th2;D8bU@t?hk&>p!fGehN&$*Urng|GJj<}lUccT0D7am`"
    b"D{1$XY2&=iP}+zKK+IBsx&uAaex9#B#l;{$~T7}qp_OA-jZ%9#df1(Z>rn0-ErG5>l{yWI!1GoIv3P`g-y+SOXYVKo#^5$5O"
    b"ooZ-};bwUQd`TYKukF8$j9KF<xnB$wuQq#aMm1A+fTq*&Z*_GrbzctXqT{wTPF%ss=ws~<?0r)4^R|#{xQiNJD#WQJQ_!-WD"
    b"#$4x&_`XdU-OZd~UFW%OwOum6^L_f{CpU9N0#(ZtpX9<^2Q-SguBBDEj(+dzYMA}%a|U}@24TvT9jh7r-mWp**u*&>=NH+h*"
    b"`^2If424=aLxhF`;Yw!wh`;J_W$qOceXjhHZOT9zK@=Bi5`FU`IoN0>p9<xf4)xNdC@Zb^B>>C!zRteDdBUq(x1vG5`A>LKW"
    b"-b~rt6rbf{Al7A9D*$KL0TeK$Q|~>o#O&;JU^wkdqdP9+cG7cg+I6(|4pwP>YxeT?fW9d)VsG(_mi1NWyUgbFY*pdh(iPb!K"
    b"5hDY|NvnRIHY-0YvEuZ^24xUoN#=rCAVH?TETiYCbrrG=rz{pVHoBvcP=r;oH$a%_paUgTCar&rufI$vbk_OAzDVfnWrHH<u"
    b"5Pm3}~<-7>o|KFO)E)*4PPm1{qjMSh}3m(=ovyH;kQ%=_CD&O;;&ffV|de89!Kd(pp+2>!n{tiIj3xK{#|GCSrpOt-HJW8h&"
    b"A9aK}XVpq|#iTB7tdr7`_wff&7&iMn9sYzm@?|w!Wi&QW>{(d8p;*YY?n}(Y9wj3<0kP@|!}6PkdSYGvQPVrVB>wdH@bpj~K"
    b"HP(SZVvWYcZ7vyM_68Vgw?s`AagaG-2s-C9bi?@JHFhq<11X)@m0;d!^<x_yuz}>E1%fmH3g=AN{{K+_S7D~nv1G1Qzkj4&>"
    b"CtM;kj|CrK+adv*^;ym3n-Al|?II;sVU^Tzi$XHassCH*lpi+Jw25sZ-OwLMHSYpVz0?XI94+)J<H(_d+Apf*C7g@&$ECbLC"
    b"FkXRh<}^>y3_$QRUeRfkl^>-mCu<O;r^jxSufdqJK37~g9B7$3{Gr{nc}L4CM>_kudxg^K|3509<B`;Xt!<1e4@^^tDWO@89"
    b"~NR(qAzx?{?_uV$@qm(%p-i=?{WPR%<>gzU1Uwjumij;GkjBnjUeC;OTm#H0MfKJZuWfkGJP3+&gY5m(asekRJ^qW+KTQ-e<"
    b">n8DU-4y<{o4}9FhIgO8{CZKh72ij<eRlId$56cgHT}}wwJpQczx?gZ|41Lcw3mESt8IMMMK43U>g;X*-uur_>skNx>FM!({"
    b"_-@RxeJ|sQO;k^{_nqkT2B05506jB=gsM~UVM(byY9kCUb*SZx!aA`Q|J3W&vE<p)6?(wm;QHW!q@tuz7qr8y-`1%H|iwk{E"
    b"_~W{_y4TU40M!{k*9}CzQ>%t3J2psSjedKG(L{!n`J*i8$BZcFWAi%egkgD(2%doNEUrTbPggb8YnBEZ1LZ|E2oFjAP4jajw"
    b"1kv@Va=h{Y!*&$Th0C9Bg>70-1(>e3eH+9&3}TxkEr`g5n(U!PvH!FvRfN16MB6X)8|_@zvfQ|H><_$jh2i1~SII}2Op`<Z;"
    b"M4J&nOGuPL-b_veSJJPK`*Z!;Zr-_9g!m4xa)z5wD{!#due!=N;?Zmw&(|qWBu5IzR%%3{fUgtm1b$F)zSL@H6UOxi8CXe_f"
    b"U2`jca$QZNGS@^h7iuC=Anfa(`xJPbGOoE8w<=Ue=XbTM$kVH6tjR-G)2g&w+*LJsjF6e-d%BWYe21DyI<OeXt_(_(?0+}GT"
    b"M0cohj!eb8bp0gdA@njpi!sHVj11#EBcScl9*o7Ff+US^J@z2iq-6BysOF7onn$xnZv0XR>$+-vD&RCR}}jr))ev~wF=f}%$"
    b"ok`Y9bx+zZm(S^U=kD|MLa@-`<-I{C}Ar!o>f7KL1#=t9HPm20bwYba$|M_hYyMe~Ps|SkYK#G5mP^<G}y5v}(cz^*=rT|7@"
    b"Rc#eeaG<A0d=|BnCn&(HNylm2tZ|NH0u`I$azP1LWeikg<Hs4qz+>~`GdU5(AyLyeoSu&QQVu3jWYC$b`{3SG6PQ&yT4CtuE"
    b"IK#PKs9_bKp%4H^x@DSJ~cqe_@0!X@%v38LdMaJ`ej1dY6j1tReM<Z1)s;jE&R+Y0F?RsUPcN472sgp7ISC8J-Hu-XbVF1l@"
    b")iZho7(i2*w=@=vIEBEH?54%YA|WoZ{&wBDKeiFXEtalucXBboIK%9kRmmDmMxS=Oq`OW&SOXyLmE(7UHBoi3Fsc|syVbPxQ"
    b"U%omqaOt~RAt<*@2Vg$E0PZQSJQT@+S#J@GBx^*3U@Un+*~wPW9_UWt4puFr|6V79KX#O1`npDIL|7pF0e>7X>1a+nMyP(9<"
    b"8~zsd5)m@LAX_QWo4L9ve>EqLmF3MGsX}6KJUG#t}X=OvrW|4+pboEz7PdE(?%*UxJ7(GIp>i^j&V5uF4i0Xo42K#U@R|NNe"
    b"%Z<(Nz_F0o2(VcmIKb*yR|AJfqUj|;L&j9F%K4p+KtS|<h=X@$u&y(^d8R<)v5*$ww`>CD(hy=AeD)d#Z$JVn)QP0<9*8Tnf"
    b")%s#qo8W@;We=YNN>}vm#UP-|uHZ66q2m_>4myDt`4piA<qOFFqZLtb)KKjFq9z_^mq*ttxD_speH0_-d45*5^Da^ZSHAk$m"
    b"%IX)n1)JSgkG-l~l(tNj#8dcut#H(28x><IRd>voVlt}+V}6(y1*GZ@R(`|!P@tc6;ID#JVvcwDKRX0eRAS3++jFffqb*A(e"
    b"@BhgXqhERrmafw-eFiI2*ddXS4!Z8?QN@yEUhoDT3q2x0(UqdNCy)+5!Du5?6P91B{~CH^~2~?LIDj^70e3IM3<?QXrj%Wk1"
    b"UhN)W#}fu3Pe*4mxy?mfvFDWt1#KRhZ}m_m{q5?key?d+<aBGbeD2idgTg8Y0W{2rz2J^Odoz!>EHMp266UMH&-IF41yVVM{"
    b"sWYFZ5(KX3^E6N-;uQ}kCA2c!T?0_MmsUEyiMGTg9}|5*$gi!*~Rg5z(>V8s_;tx@C;17t0!cPWb}|4WU<XN_l;7ml9@=U6^"
    b"KFbM<sQ|f}XrL*tke{G#Bs`RdzWsd8M;kPx!loI)&v4*h7USK7#3Ngz#`oe;sddup7m0xs}-GhNiZ}5#0Q8MdZW^$rZYDed-"
    b"BtkIuSH%DTt|d5;wu(v0Ng%PYKm_s|fGmOit<;Tp4)_ybq!?t_;kg4EMbo{=8@@5qo3+sv05sPFna^r+tAy=_^Mio&5C+q}1"
    b"rRpLBxG2!WM<;K$1N=JANY>@;VF&zf`GG)c#qW)Y&WsRx>c2i*s@8sY;DivU#m-mg_t!MlX%uT#=^IRF_z@H-kQZ)FS-%l@j"
    b"P$`XRb*AHTXS&u^N-_V8F!hDDZf!2a{SLJ?UBZxkL697HY16+h~;p|6*Y=08}OG0{}H^7M=%v!4)A&CAZtwL|ivLU|AO8S&b"
    b"1KZDI$_8+V;zG&OB$c$hM*GM}Ml8E*seMbvJ95ljvSt5`+*fd8>EO9!zT<YMknrZxk9FmaV~5I}AV@Wd1uP7!1T*Ry2>=*~="
    b"VTbMW22N=Xcgtykn?;b?Y-T+o?B!4qWVF&t9h>*U?*{z_pi@-$UVN;e95g@)fKLxO%Gvn^dhWCKS?6}r=bNm;g!q9rL+WWS{"
    b"<F3J+Nw~uK2&(zc)YxEI@;hXOYfVKga!6RrAJ#i=52Zn}S{?9_rOkkE5KCO|09=AD7A@qCWEE_nYjmMo**Sgzbdy14%)90u9"
    b"NUGI7BawOW_sk@0u8Y8tg?BlIxe{Jmm%|(<2Brrja4RbGqxd{Sf<f>pex6pu#5tWo<~zTep_U~EiBl~a~E^YfGNx=CNy&Vto"
    b"&OjO&Y}~rikg7JhygW0d7i>k_0fouVR(>1b_>Y1ys0w2J?+|;j*(1nh)^|@Z1^1kKQ=axA_g}f%}lx)GtKl9%w8QLM!H1TGn"
    b"+p&VxZP|Aj1$UP1>@ta|Ud1AVm(QdL$_4*{awMKW*L_#fy3g$)W*%jADZ)yQomuv&X%Rr|uV3Y7tvyU9050^qo)lKZ(ae~=u"
    b"2XlAzzjrhc3T3r|c&gXikp5<Gpd<)g7KPIhqS{)#g{MB`A4RZ+q-PU^oglDV<YdY6=%q$q;u)ca^mH5uka8{rM_-4urXgtuY"
    b"BDj(12JuuNMeERVH=P*|72sUxbnG1Ehu;zbHd(}O*SOckLz{q{;Wi8CqYza9Rq$@$dS@0?JS{jNFsrU(+A^MRA?+>Y*_Ngf3"
    b"OnE`a=cxrhCiPmJ<$uWjJ1`kKT*xaMU@4%DC32tJ_`l`W_txOV<^9{j563mJFPbPWpzqcx<;0z{Ne_f+6tB@PPD||Ejtes&S"
    b"W@0glWwJ_EBzC=RFimN;v7!4~z$jy%ohmO9XqO9a!)f>I7>VvdR~rAIr-bSOnW%k!phjnq)`=!6}3kXIjwciL{0I8a=hC8kt"
    b"5F_s0<sM>^(Q!}$*IXe*Pb%C?PP;JOA0k9ACbN8gzDKY&^KmfTMk@K2Y_@W%BHVnMByin&TReNI5tR0`Hm-gYYi>opc2geL@"
    b"M-uTlt*Rh7|mKzRGTS;xH{064EImZf%KFMu9U@Aq37RTNF<OgV)utq$)wBel)Jz>nP8B>Yx7W3c1c@_$N+vFcq<p`m*SxM+0"
    b"b8$9^1Ss`f?;(K7REaQrp`iV0s4oBzF3@efP|k1=W|r`j?|?zD4wg+R+j<WcW(pK63l66|GY04-JYVfXf}?+Upe_blaG+!a$"
    b")LGgEGkDu3&)MXSIRL$o)Mpc8(8>IQN$+S7?FbRYYia?VF!6#FpMT6aGrPuU0o>UJXL1mIo4W(Dq(StN_sn(dN{*%=rvRc$O"
    b"%FKv~vT1Z2A^fKQIUoE3jxlH72?3+<Qj;hW?#0lLz9l94`zTEun(820Y_>?@Xd0pf*A0VSfQkwnu<`YUFRMLV<r{>L5~Rk3!"
    b"qFl53`K_>DQ2joXQ#P7}W!_!Z`Zv>XoU1%5GrcIZHg<IM^SI6->R<SUdX5_T#C5X*8~(!;_K@|Y4yl))52?g7d<W6UDaAu!Q"
    b"fz#I%<tTBucj3yFv#0Df8tK>cY(%${{@c19?@m+rS^0B7J<Dl849yL>WPH82<1&206XhWadV61b6x4+i2@m#_9AMLS!c=+ud"
    b"^tSZn!_!d}^8Le@rg|*Sc_O31@jV~Y`>i6zn}221_4glt`S*wSAD^b37MQjD$-kw?kFVF2PU6LHA|nmW$PGFGL5dT6lw-ya0"
    b"hB~LIVT;<A$KddeVqsG**v8|0I&Vz`&9sDDDN;81RqC!+rQN<+s3~1d>o1(K42|C5G>1rFR1c>TDR*cR*U7HJB?1I2Ezolf?"
    b"~2w$JCUN*#^iap}M%28T|C{8+huvdHlcs55=cr$^"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure._moments')
    observed, bound = reference_case(spec, np, original)
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare_result(actual, expected, bound, spec, np)


@pytest.mark.parametrize("api", APIS)
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'moments', reference_measure_case,
                          compare_public_result, STANDALONE)


def original_runtime():
    import numpy as np
    import scipy
    import skimage
    from skimage.measure import _moments as original
    assert skimage.__version__ == "0.26.0"
    assert (np.__version__, scipy.__version__) == ("1.24.4", "1.15.3") or (
        np.lib.NumpyVersion(np.__version__) >= "2.0.0" and np.lib.NumpyVersion(scipy.__version__) >= "1.15.0"
    )
    source = {}
    for name, expected in SOURCE_PINS.items():
        raw = Path(original.__file__).with_name(name).read_bytes()
        assert hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == expected
        source[name] = dict(raw_sha256=hashlib.sha256(raw).hexdigest(), canonical_lf_sha256=expected)
    assert np.geterr() == dict(divide="warn", over="warn", under="ignore", invalid="warn")
    return np, original, dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                             skimage=skimage.__version__, source=source)






def metadata(array):
    return (type(array).__module__, type(array).__name__, array.dtype.str, array.dtype.metadata,
            array.shape, array.strides, array.flags.owndata, array.flags.writeable,
            type(array.base).__module__, type(array.base).__name__)


def snapshot(value, np):
    if isinstance(value, np.ndarray):
        return metadata(value), value.tobytes(order="C")
    if isinstance(value, TrackedSequence):
        return "tracked", value.role, snapshot(value.values, np)
    if isinstance(value, dict):
        return type(value), [(key, snapshot(item, np)) for key, item in value.items()]
    if isinstance(value, (list, tuple)):
        return type(value), [snapshot(item, np) for item in value]
    return type(value), repr(value)


def observe(call, image, kwargs, events, policy, np):
    before = snapshot((image, kwargs), np)
    prior_policy, handler, buffer = np.geterr(), np.geterrcall(), np.getbufsize()
    result, error = None, None
    with np.errstate(**policy):
        selected = np.geterr()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = call(image, **kwargs)
            except Exception as exc:
                error = (type(exc).__module__, type(exc).__name__, str(exc))
        assert np.geterr() == selected and np.geterrcall() is handler and np.getbufsize() == buffer
    assert np.geterr() == prior_policy
    assert snapshot((image, kwargs), np) == before, "input or parameter mutation"
    messages = [(type(w.message).__module__, type(w.message).__name__, str(w.message)) for w in caught]
    return result, error, messages, list(events)


def reference_case(spec, np, original):
    image, kwargs, events = fixture(spec, np)
    observed = observe(getattr(original, spec["api"]), image, kwargs, events, spec["errstate"], np)
    expected, error, _, _ = observed
    if spec["outcome"] == "fp":
        # NP1's BLAS dot does not dispatch contraction FP flags; NP2's matmul
        # does. Retain the actual profile outcome rather than invent a common
        # warning/raise rule. Preceding coordinate-power errors remain visible.
        assert error is None or error[:2] == ("builtins", "FloatingPointError"), (spec["id"], error)
    else:
        assert (error is None) == (spec["outcome"] == "success"), (spec["id"], error)
    bound = None
    if error is None:
        assert type(expected) is np.ndarray and expected.dtype.kind in "fc", spec["id"]
        if spec["api"] == "centroid":
            assert expected.shape == (image.ndim,)
        else:
            assert expected.ndim == image.ndim
        forced = initialized_zeros(spec, expected, np)
        assert np.all(expected[forced] == 0), spec["id"]
        bound = error_limits(spec, image, expected, np)
        finite = np.isfinite(expected.real)
        if expected.dtype.kind == "c":
            finite = finite | np.isfinite(expected.imag)
        assert np.all(np.isfinite(bound[finite]) & (bound[finite] >= 0)), "finite reference has an invalid allowance"
    return observed, bound


def compare_result(actual, expected, bound, spec, np):
    assert metadata(actual) == metadata(expected)
    forced = initialized_zeros(spec, expected, np)
    if (expected.dtype.kind == "c" and spec["api"] == "moments_central"
            and spec["center"] is None and expected.ndim in (2, 3) and expected.shape[0] <= 4):
        # The fast analytical source casts the whole raw tensor to float64
        # and back. Every imaginary component is therefore structural +0.
        assert np.all(expected.imag == 0) and not np.any(np.signbit(expected.imag))
        assert np.all(actual.imag == 0) and not np.any(np.signbit(actual.imag))
    components = ((actual.real, expected.real), (actual.imag, expected.imag)) if expected.dtype.kind == "c" else ((actual, expected),)
    for a, e in components:
        assert np.array_equal(np.isnan(a), np.isnan(e))
        assert np.array_equal(np.isposinf(a), np.isposinf(e))
        assert np.array_equal(np.isneginf(a), np.isneginf(e))
        finite = np.isfinite(e)
        assert np.all(np.abs(a[finite] - e[finite]) <= bound[finite]), spec["id"]
        exact_zero = forced | ((bound == 0) & (e == 0))
        assert np.all(a[exact_zero] == 0)
        assert np.array_equal(np.signbit(a[exact_zero]), np.signbit(e[exact_zero]))






def reference_only():
    np, original, runtime = original_runtime()
    rows = []
    for spec in CASES:
        (result, error, messages, events), bound = reference_case(spec, np, original)
        rows.append(dict(id=spec["id"], api=spec["api"], error=error, warnings=messages, events=events,
            result_metadata=None if error else metadata(result),
            nonfinite=0 if error else int(np.count_nonzero(~np.isfinite(result))),
            initialized_zeros=0 if error else int(np.count_nonzero(initialized_zeros(spec, result, np)))))
    print(json.dumps(dict(status="REFERENCE_ONLY", native_coverage=0, specifications=len(rows),
        api_counts=collections.Counter(r["api"] for r in rows),
        source_returns=sum(r["error"] is None for r in rows), source_errors=sum(r["error"] is not None for r in rows),
        unassessed=UNASSESSED, runtime=runtime, observations=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true", required=True)
    parser.parse_args()
    reference_only()
