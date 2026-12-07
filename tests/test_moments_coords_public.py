"""Moments of coordinate arrays."""
import argparse
import inspect
import json
from pathlib import Path
import sys
import pytest
if __package__:
    from .moments_coords_cases import APIS,STAGE,UNASSESSED,cases,fixture,error_limits
    from .test_moments_public import original_runtime,metadata
    from .test_moments_derived_public import observe,result_record
else:
    from moments_coords_cases import APIS,STAGE,UNASSESSED,cases,fixture,error_limits
    from test_moments_public import original_runtime,metadata
    from test_moments_derived_public import observe,result_record
CASES=cases()

def encode(value,np):
    if isinstance(value,np.ndarray):return result_record(value)
    if isinstance(value,np.generic):return dict(scalar_type=type(value).__name__,dtype=value.dtype.str,raw=value.tobytes().hex())
    if isinstance(value,(tuple,list)):return dict(sequence=type(value).__name__,items=[encode(x,np)for x in value])
    return value

def json_value(value):
    if isinstance(value,complex):return dict(complex_real=value.real,complex_imag=value.imag)
    raise TypeError('unhandled raw journal value: '+type(value).__name__)

def reference_case(spec,np,original):
    coords,options=fixture(spec,np);captured={};prior=sys.getprofile()
    def capture(frame,event,arg):
        if event=='return'and frame.f_code is original.moments_coords_central.__code__:
            local=frame.f_locals
            captured.update(center=local.get('center'),powers=local.get('coords')if 'calc'in local else None,calc=local.get('calc'))
    sys.setprofile(capture)
    try:observed=observe(getattr(original,spec['api']),coords,options,spec['policy'],np)
    finally:sys.setprofile(prior)
    return coords,options,captured,observed

def validate(spec,captured,observed,np):
    expected,error,messages,checks=observed;assert all(checks.values())
    assert(error is None)==(spec['outcome']=='return'),(spec['id'],error)
    if error:return None
    assert type(expected)is np.ndarray and expected.shape==(spec['order']+1,)*spec['D']
    with np.errstate(all='ignore'):bound=error_limits(spec,captured['calc'],expected,np)
    return bound

def compare(actual,expected,bound,np):
    assert metadata(actual)==metadata(expected)
    parts=((actual.real,expected.real),(actual.imag,expected.imag))if expected.dtype.kind=='c'else((actual,expected),)
    for a,e in parts:
        for mask in(np.isnan,np.isposinf,np.isneginf):np.testing.assert_array_equal(mask(a),mask(e))
        finite=np.isfinite(e);assert np.all(np.abs(a[finite]-e[finite])<=bound[finite])
        exact=finite&(bound==0);np.testing.assert_array_equal(a[exact],e[exact]);np.testing.assert_array_equal(np.signbit(a[exact]),np.signbit(e[exact]))


if __package__:
    from .test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records
else:
    from test_moments_public import assert_native_measure_api, exercise_measure_case, standalone_records

# Complete little-endian output words and per-cell allowances recorded from the reference.
STANDALONE = standalone_records(
    b"c-rk<S&tsMb^R}TmH_Tckk|MnfRU%X7>2>s7Shu#v?M!|Apbq*u)gXdt6RND1ILs3+J+={ku37^F6WY`IRE|br@Nop?U&DgD"
    b"tCAH_45Z=KlGcs^hK+8|MZ93uQxaE|M2dgyLtEi59W{W-wFIQVfdGjqKv=uC<kF=5%2yus)wVxX9ND!qFWHcvcV|3$7R`tYo"
    b"cg0D>dl$?vLo?8v}G^9^mxGhaXvtSbkJliqg%`@zU^k0)DDdbQNwYyXVTjh@k6J6Hwol@cXljozR`KO_JpzT4NbA5qbQb6wB"
    b"^16&I4*>c=s41@Usq+W0)$*D%@@{K>y-h@<}$<LJkFmnif@1Y<xQ{RJVjkU`Y0n<>IaQ94zidfm8O&K0~VJFa54#+%-h5z5y"
    b"1xIWg`HoOS~b5-e9WwFjB4AlviJ^IKkdmmh?2K{;Aq$(7xV*mK1^@<|tqDtMOZ?(JFQb>_yA#E-(CHywBzmSUevbrLw9^(zE"
    b"wVWxgP_=HYsOCiqN@macIwc=WsYw{m=g%$T6I%HGB|U@y`mA@-%+G7+b$*WeCQoI|+RV=(cQv;!b$uR%)bsOXggERV2<On@@"
    b"l?pz#r(b=x}VE3cXjlygtc=Sikk|?|44~2j)zx@K3j@}`po6*h9&uZy2^_9M1A`pKqu5urV@?vr9PENn8i}n=-)nw6I~u<D$"
    b"!h~5{>@+-hb8e`>8}iA7v`hF&-tTM11~~66xnW!6RSLF3S=wWqomHu;$@mYs<qI=-~@Wff0<_QE$G$YL+u>$KbcJd9$@o873"
    b"pFp+868#lTlYSiDc=vR>Qr%CePRXBl!+7quvtzehR3?Tz{^SC$(jVuqTx$g(wM_^_I49_67?C>u4@Jk%t0mjb45w|>jTe9~y"
    b"IMU2B|VJf4Y2*bx2p)G&k1#Fgq1-^>UWs2kd!j&PP-aOQ`!E;)?5A)3?u)Wn4z7HN&XV3OtsnI@&CWmhnMQ-x#lFyYFVU!F1"
    b"&*yeC11x!NMwqB|X1%O1egl<BV?OX?L3g{kpoY;KiBKU$g4OEIe|ed!h2FWCPri7lM0Hf<v=6P7M2l*2%oyIWj+k4*PziWXu"
    b"1JDSVreAH!67=p0y!1NSX6d3&?_M33f<7TQ$6V*tYlfW=8MZdU%WF$7=2(hxEhGc!?a{gjzNd@qs6~X3X)5Vvd6kPsIF143V"
    b"2hPPiV3smc$V)a!CjtsYt;{0B<i{$|XZ0#j)(XgZ*;CI&%Cu5HKi83M!8_6>EtAC@|UrRc=}MTp$%;TtR)8f-gB&%sCZ|zbI"
    b"&EXhS1Lw1UQDdQrFv)`xMxp(L>dT(n0#N+y{ayki-<<D)MSu(upf?ZF3KAXBxyuR7;zGU!&ZevYZ})p%ygP@UvER1fo2lt)k"
    b"AYuJ_zF0*}6-SwJEL<nO2gh*6UcRm@<@xyux`-KIMXdD790Kp2YU#xC6iD+|!YPU{RMr6eVa+OfrjP|rqXFF9~Fgj!4aEA#I"
    b"zKwpZRX*FCq41XVeKjV-<T%lU_tl(24oz`^C_mFPd|;A3C_m(d`BaxH;#g+;U;sjbatO#ZbKH%~Sun2HC_n3RC{AbiS)I{;D"
    b"mvJ1jD!wmM&~TEbXvk3Y^MCI@L1sCmYN>=3o8b)5ixQ85C}~j>z5kq`w&CHXcSB?;kl2k&{VT*jq>Zj9#Ul3b7_>fR!v6(_g"
    b"E1MfLW!)0#t33gkn;D(YXfotzLR!TAzR-M6$I;Gu8zP0|%C(*OBc*P}adHU?Ya@O|M2)ouie7@-Hr$tru4~|Eg582)R~TH`>"
    b"FW2P|Z#Yy1Wp(a)ig7x73hdBGb}%+HP39Ndgh=K8R!oL4+D;p#x>m*@6g$OW&Ua+>i-cLSpA?}D*HG3WZC+5>L{MuG{~N8u2"
    b"=j`mVnjR~&v6*E3U4|;wM1zqr$3BBc|ev>O6YYSfTYVN-Py07>NFI(`Qg0<&qKCtz8v`65`t9(_O-v=+6W_*~0mNWh{D%GCW"
    b"@yocpUv#_lkN7^%-<x&5IY}|gD<Kxl^>ZuzD8oz0xjo>Vp4Y!ne`22G1=rM$_O?XRrty0&aV(QI7`T<Az7L&V>1Yox(3bg89"
    b"rPm4zUZ?mb$UOM&OCmsPZi7j4cyASUgiQ6F1-a85k05z!++Uh{&1bGPwR)2t+YwMOGcEL^dmCxPx{`Jw{Q`Myn}**O!|;?Eo"
    b"lD)kT?)DR6-sIcbLREw_Ol)l%wpAMPROb^oKYgjxvG7C|}y=9ijV43;bL^F6{{<=Jo^<19AI@`ff(_as<a|JOC1->@McobsX"
    b"c5v(=*<4yV(zF2{V0gGoJ<2_%s6lxhCul>3KK{~^N|F6W_4ATi4B!A06xz626;`@Xr9hcbZ#Fz7>j0*N7yOPN4oZciXF>f4J"
    b"$0gxEuPlwAJ8QH^ps_XWcAAtly+Vs9I8{3D6@r#k6J**!*z%)Msi8j3tPXhw)L;nO4^ZF4;%<TyzMtgf%?U-tto)bvS>scG3"
    b"YTutT(*dy8M|&5tZE}`B!nI!XJB|52tRGy6JjP2PQSC9GELt1#+s6+J9`cU6H2@%#<NXAyb&_9o(vQ8RT|WRM#{4hOqXY0Q`"
    b"*@L{7l6@+_Q=(^@fP>_W3<4jWBzfoP52vkw8v;6egMz%1d#YsLE%2#d}9~zHJfYzhwxbrJ}W!m_sq?Qjzqu)2~dQ{b=n+wVv"
    b"`NNU^M2RRP0=i?pRJ%1|U-4B`=w`y=EeB-!1$Hn~3`Mio6K$)}M0P5PJNR7sLighJdt>e4C3A(|!%pu<5yV?BB$wl;NN7=1@"
    b"L*F`(pT0L}S)f2vF$%HAE)G`9)301&`Q0)7kVs)`MOM*2-sEh3YFme<g%G`U#FlmOuk8&2o&hE&(h?oV2Vvl#XPrnuIxMl9~"
    b"4*EJk6L(vte;Ucaw7Ps0>a~$#~*0;z8OIFb$H)8)tplU~&pplpG{c@nj7|}MdKYI}wlk<_Wsi2~_$PSPZqkc9N7J3MHUw)l3"
    b"eb4UYRhh2Jv?!B)&NIDHodV&_3+gmyYZxZL?V&C}LUL(8lAptk+sx$SP?uZ>n9fwC0u6v*&_3$zxgVRuW$gV?x<Dook-a135"
    b"mXpmj1q<^-sZ=9;a;yne9tA80E{d3`Ov8>;|~<bG#)^iC0T?*WBhpVU;woP+@-yQ<OGpuA5Si=R3syNZOqj%`LSj<80i?cs@"
    b"$}v<-+|Oq{muucgf%hkW$}`2eU#scWIEc`QTM`vEqGNvv%o;`$%|h1M0$Ts{k@X@)afUWsRAqQhfhm?5)ZGp|*bc$(@HG%y+"
    b"i&DI(i`Jokag&>nPKj$UvhFYdq5xhTk^s9>Dp){^GoL-&dCx@Dsi+)tN9Rs&_Ov<9elknkEjLi486J$Qp09mWx@sZ3r&3&^W"
    b"dg)QrX@fU6gI-mg<)BxhiL@OYo(gE&rk1(Pbt0P7zNZw6T+{MiboeuXSc4vh7Lf*zdthi$G?T}I{2cJ}xr95|ON$zi=?1~9J"
    b"!gEz5x9CH;eMMlZkWWFz=?h+)llFLj)=)!K<r!DbSg)cL@@Q02xgl8&_-AfVqF{Y37!PEMb(JdVm^|7yCU}^RKt;$mI`4B*5"
    b"U?Bi;*mjB7=r;WF3`6EhzV_XAxLf+_KcP`6_`N)lzv_Ec}_O%k&G?LoXFg;saEbHOlBmX@yNJ)Jis$Oa(4%K$3l(dNR{14`Z"
    b"x~qa*Ge$TE+H}`T`|_&=cE3<cazOy|-+S0k!50kXsq;Yuk)Qi_n=oM!U7I3dvxA77YiTqUP4D<96|G@+R_F@^JV~%*ltK>d2"
    b"#vWO^izc<*pX8dk;tas-&b2v=0wd#@g7zo@#EOKce~qSQjq)e%3Smyl-&bpJHNn3!x?x4FC+yoXyYTJT*w?2ENxJ|3P%M&=n"
    b"EE?5`mWwg*P=WS)O<z#TtG`eQR_g6HgQ$PSue1FXQcvWOTHN|OP8Ktvt4ei^u9v-<%8z)zr)9Oh&_7Br&$$QKO$sYnD%;aJ;"
    b"a8dC{?hp*%i*;#sbC7sF6X>G7S6<d&6q0Y~mqNp!D!jJgDM`U%YXgJ#H3G@gfI@&V!a%}iP(r3$qlXJLoIl)z6HPm31y4DKS"
    b"4rdK+HmK;AO~#C(u}fY2<UjPg97CO1f`Auj~-x|hklmGt#p+0R&KUt%AavkDqsuQqe##{1g2!9_2?aWNAY@dDINX-ULMHCLN"
    b"j`>UHgpjc|3Iq=37mr{B)>N@~9wYp1KrtSeW!$TMSGZ&ZQa&$OI1w)WJQ>Vk4wdffy*i&SN?1V6PU7T`*7!pW18;+=WMF&3%"
    b"3PPQmuC0Tkc2n|%coS3q$E6jwlT1r%36aRn5=EkN;m`SO0&dio3V2<z#0Q|t4Z*XP}>r>Sdy<<wt1^~YGXoR*&Y6C++t{ks-"
    b"Vr|V{p|627vpN2a-pEfHIc=YqcewLcL<m%65wU%?9%LegI5Ax0a$|~mP<<wt1^+)xY%bBF5sXt+;EywfVXl;8r0Km|C$kyEj"
    b"FwT<HApmOY-X8@p_oszb2r#?0sQ5C%R6Juo@gH;vS?8vpios?JRN|C`xmZsu)#ORTARwnqwGnpV034uE1T9iDAS4}4MEj1gV"
    b"Ke-;g4ZjgJVXyH5*v(?e2Pj3o1kvJB4j`ehP!{#mX<8ZZv~zxdmxAH?2!~K9@OJ^Wc~DRtd#}+qT0m%CETlth{35AV+>3Pq1"
    b"@6F0E#W=+pxTz0ZJ4cM@caOZ__2@7_>-m6-gizaNn~4uq1#~0}Le)+(|J4lq6FK>!p)|?k2cL9_DqU;JM*_Ni0@_9;a9vUIO"
    b"tC?K^#5c0O4NKVzUI6?lcjgcLYGV}k(*M+hK3F~Y#pBm|TQ5o*2&QPpt_+C&9m7KEh`ENN91>(L245rZAzAOk1hMkTWI%>bH"
    b"_h8NK(z>JX)9OQ3ugLgs+E>!{DB={i(WEvzqBih5eL)I#j+NMZOtMG)V%b;T-<W*qD1@H~=MUnpi-779wBCo;cAQHn8)@(Pv"
    b"jP)T4RFU4;;WbD{0!~6uBTX<dz9DG$5(eQDW7I%t2v)9W$qd5gOzt$S(F_7M1c;ZIV2wh3k}@ERS{=d*5LkzJ0r`sMW-)irG"
    b"eZIJo83HGRFO(TURCG%D!4@tb%DMb&L?oX@X)3)NhqXmBGwinm_&I+s2yGs$iyQd(l=i;grO`_1UiijjH|JnB|^b5LsVvZrI"
    b"SZm1pDx;*3#ffQooog$>?AlT_eLHi;7$QA%wz1f&}c3G^hYsH|ldoXz37VN5-YeLcyvznhfkslHa5{asik#^oQ?%0%4j51eI"
    b"ij)Q}s&9I{fb=ipIxn~6un?NK&}*j_e7)D$3Atz@85LCF=LD^H>WUI*~c)Q%iI)m3*+RhFxhG9rr!cIZ6ye>fb1hrm61^3<F"
    b"61r9JEVtVVf)<6*5OO}T<o0gC;DfVZbHnu`j0V&3K3T+<10V;z|iHagJ6XaBOtB))o=4#0FWf?9i1t2mdn&J49$3mxs$e*j{"
    b"83iH(Fde@tz_c+x46p$NW<+f)5)qM7c7*gi#uwnauo{Nx1>WDOO9%%%yayz!zzu|u$SMG03fjYeL2DZ!1=|-_Qzzc)FcNrH0"
    b"5@+f0jlWZ{YW<O9Ep|Ie7^wp3c(N`H_o?oh)grhLzjW`N4EiR%98GY_Nw?4X;9s<KRNP~Kz4<v{FzD#8>7wqya4?vgc=xohO"
    b"crM4?MoA9vbPirIkU8D-&ETis$%^hK)jXGa7NeaMwA>&=5+zW5xnoRSjZI0Gk{?@<y0Zgaw8`K8%nwD98`_Df^G9de|MZ9qX"
    b"_jNbKQZG88COhxH@CN02Fj*pc#=-4bsrRmXgz0bW;Gr3m0gc{@NzSgT_$jQJu9SMXzndP@CKaG+Q}L|Cc#e)u5(!vz263g-("
    b"|K=i6v!Zs}<UqYk@RD(z?<!`7f$iB1y$|wIJkogR&X8woy;?-G@0qKzZ;r+mV$}zYDSW+J$$f%@sB(QRQBY7Q4Lo1`<d=Z$m"
    b"h0BL_SqnrPfwiIk7V$q1eYVo;NEJa`WJaiwp(DN}0T9mhwFsdKTG9x`FK1xC4>IcKL1q{z$ecH6`a}SPVAoHN)=xsVFLWlrA"
    b"?-|I)JPqJd3YP*pbgU*>!bch{c;fE5E=3@K1TnLR#1uY?C*cn|E0d!(H~NISdCaeo!SIq<Te+<Z#c+wmTu(V9x_MbFW`9-A|"
    b"+|FEN3mbx*AJ{mp-l^k=P?T^V@`m+ySY8lypTfanCYrPay%~*(HL~<NnX}5!KK&bRSv{1O+fwkP;#c!<5JK^LS4EpX<YpknT"
    b"E#n2`B=D9pdg5BKSB=kGh@dpUjGF-h)tF#qg5U3N&%`iDl3nsHln?f2U~-`&@CFVACC@A1EHe1o!nbMp8bk@=gDX%u^xFMY%"
    b"C(l-h(eFN|k$N!l1qb+9p-u|Kl2n6w9elbFX&T`PFf0Q5rlsa}VkZfDhfq#@RQR=pZ$Xz^+51v$o#8BeUmS3E8;MR;lW)Uq0"
    b"=~uKC0W4hN`xWqK%djKwfaZvb5Ll5Lmu9+JE#$I5KS;>fxATzQRT3P2l%TPXM~w}lA17=iyAd+ru?neVKT6<Gn%j**!$5#DF"
    b"dnP|5o*u~i3pAzip8)2kepd=0NV%xni!1l*UD<o?R?XRypiddz%MsFysEkc$1h($-L$j2dkw2dLYxyPn!6|u-y|~s#uU4eV)"
    b"=@|EE%?&zF|~LdxU|$wl~Z3x3_;hp4YX1nN?(u&lcSDO(Rx;duNw2#O+FQ{Ls}-en!ph8$i><h*op^){xXK?SWLM=WlQScs#"
    b"FbKPk;OBHQ)A?|R^OJ@C68_+1bDt_ObC1HbEm-}%7rCjET(^~;CfU2jtP_1vU#S+mby+NbN+2iLC;Ui<aIMQ!feU)%lX_Oii"
    b"mhP@l`Zm7E>*bRO+?A?HO2eCVX-Qah_-W|v8Aa+Oaod$n4$g_dHWbkJLJ{#oOp`0DW+2GFxe0D%*hjMlh&l!BXtsm3v)#R@x"
    b"|7Md<_3rlO=WCGv^#u9)<>ycB!^hh%(!Jf{&lD{YUU+``SuZeqT>t!B2=jyO-~RrWEj~;Q@{*4}U7j`ryIRZbjphG~_LJIth"
    b"2Dg>tBne|=CE%QA=9B#am=A}^9jC3uY1TEiPpZc*YGDiny_)(CW4nNI+l?US(|g}s?ZnKw)w^GRAv8OZ(#v_1)aD{gj@;E(f"
    b"870H_{{|c-7fT5|iehOY+=m(+0i|<4IYnE=7SUj{b9tMp@Kw5q{Sw<f_W>Lb_z|xTqJ^=1AMKBCCMOH-{W@h=_ExH(tlY`v5"
    b"vm)!{kz*auPIdAmfWW|Au7lpjfFPELAdHLN=+I;h~`>3iahX=-bqk)N@DXSu1NJ(F?P*Q5lrm`JUPJha8CF&^lM-~hYOfoXI"
    b"Ux%JHP$XaFf%_@&Z=)bk-#-^A<nkh9hWn&Wjc8G>7gFdOv_-JJHH`g%nYX}qh?(XJCapC{ZpO>S=Z%!Z(0uPJY{fGZ*_jgxg"
    b"|MeLAW!d_DDqlX{-KIC&JU9BylIh8|9OHInPd-AQ&d$_~%n~=&C-Quf!q4sF>5AyWjo<kyTsvRYi@>VZtHnr9Tizea@_d||_"
    b"2VkAlAF|TL56W~4Gtt_^n8(*f_BO{=XP4m+y~}@z04Om0ko9qVx{2h>7p++U&V|1W<F`aK=OQXlT?GP`*0DGVMkLgt6^iK{e"
    b"DptSw;T1xT#me!@x2t&*zeE(*5_{x}0CQb@>G97uDh2Kl9QhQJ1m=Iyv3Cyr_<G^R0P2be?a)Bkfqq`F*SEjKhmb_2C4TTky"
    b"t>i{6M|{?_HQ>e%_KhWQp{8|H0=9Fpg@!M9YW2&2Yxw||7gjr~crx>hr-=0SCK+D?Ew%|{t}*pG6eEh*AgX4Oge_vz=?T)G~"
    b"LxojMn?K-jx*F#=NlyZ>YkRWXL^x-vI{e00VMQ$VSMI6oru60C)C{o!jDt5e}P9P*$-ZpEqXipgZIb!6<L+8$GPDRc1@B(>B"
    b"%ryEo$cK<gY=K743(z2cpQ$E74+@>^7>S|YR|7B90PZ7a5o9kcdy^VaxTn#NoxK2%ujpQp>F`1|-eeexrP1@6RaGsy*;Ii%u"
    b"8sAHTw6n<C&jL79*i=7@?-qfW#?;AG<vo-*=R((PNN?;E_W<o<z<_uX17L+a`)4xoA#g6$`!!;@4<*?p6$vNabmuD^l^O~)~"
    b"hi~km>n&vpSt3x?evQ>*f@X*7u3F#2f3@@pyT<%JSrNc&*|3zHv3<98gy$nAWT3a}{B(Z_|7=YU0i7ZM{l#jdxY7S7qAes`+"
    b"uR;&L@<a$U_=fkIm+C&?SW>-7E@s^q6skDcCc{AZZX=Z}BBZS_O_In|Hl`rjyc-G8ItsyOf8eYsD!pKsEaR{tJky!I3sufLI"
    b"uXHI0iaw6lI6B)0a$awig#<M3fUi>y0uRlS?3onuJ!b--oZYASozmoB+Ig#<&iHz4yWW2JH@uFVIc&#ZllktpQ$#@X#O2+HY"
    b"lkr+Uk@3Wdj3-wzUTG^CPuQJKxRLRkU&(kfCAE<8@=C@d^?xSg!J8~(yyQ+~Jh77Tyj#h5yxDao<GHeu@$lP~jHg#J9;UO9@"
    b"lsvMcvY=rJXu#VUVwVeWV~WmGM;nKlkt38$#_+-WIX2bGa1i?m5f*0O2)$~|J})W=|skhCo*1qfsCh5WIT5w<AoC$Pp)LVrc"
    b"Y$NbRy%$Uzm&+Ph`BllJRt2$#{GDfs9vIG9HwFA>%oFBIEUyjK^!uXEL4_D;dw*m5kTi3uHWhBIBi%jMwYNzx^f|FRf%e=~p"
    b"ryjAJF^xs{Bk^-9J=lChBS_yz1t##8M?#_KB?k3_tgj0d4TOUC12&O*i$Co-ORfsB_{GG34?84v67CNdu6x{&d($aW#)=@S{"
    b"xu4FvhS2CV|ij4R9<L#es+M{jR*ImQ$+uY5+0?zmEZoh{V^w#{O2mh-pU)AL)b@_PPzk^Z2?WJeStN2$A+3VV$Ib?5bf98<A"
    b"wf$9Ho>G^)zqb2+bN9Coe@pkbul(4zA;Bzz$AQel#Wif5?DVPfkGB7fmmh!Zd;R$bHmv*faqzL<{f_(_V8DO7`*{21U+(Yk?"
    b"y-{ZzTVbnEbwX9oq45%t=tP}&Pw;vfTGPdA=S|i5Vb}3>l5hJbwAdy_S2^?B>leo_jL2MJt)+Dy8VyGzrAgLhVuQjeHhm|Jb"
    b"u2PAO9tNYEL}fPMAJ?y#4g`%lYyD{4W|4yvq"
)


def reference_measure_case(spec, np):
    from importlib import import_module
    original = import_module('skimage.measure._moments')
    coords, options, captured, observed = reference_case(spec, np, original)
    bound = validate(spec, captured, observed, np)
    return observed, bound


def compare_public_result(actual, expected, bound, spec, np):
    compare(actual, expected, bound, np)


@pytest.mark.parametrize("api", APIS)
def test_native_export(api):
    assert_native_measure_api(api)


@pytest.mark.parametrize("spec", CASES, ids=[s["id"] for s in CASES])
@pytest.mark.parametrize("workers", (1, 4))
def test_public_values(spec, workers):
    exercise_measure_case(spec, workers, fixture, 'moments_coords', reference_measure_case,
                          compare_public_result, STANDALONE)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reference-only',action='store_true');parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    assert args.reference_only and sys.flags.optimize==0
    assert not any(n=='slimcv'or n.startswith('slimcv.')for n in sys.modules)
    args.output.mkdir();np,original,runtime=original_runtime();(args.output/'runtime.json').write_text(json.dumps(runtime,indent=2))
    summary=[]
    with(args.output/'journal.jsonl').open('x')as journal:
        for spec in CASES:
            coords,options,captured,observed=reference_case(spec,np,original);expected,error,messages,checks=observed
            row=dict(id=spec['id'],spec=spec,input=encode(coords,np),center=encode(captured.get('center'),np),powers=encode(captured.get('powers'),np),calc=encode(captured.get('calc'),np),result=encode(expected,np),error=error,warnings=messages,checks=checks)
            journal.write(json.dumps(row,default=json_value)+'\n');journal.flush()
            bound=validate(spec,captured,observed,np)
            if error is None:compare(expected,expected,bound,np)
            summary.append(dict(id=spec['id'],error=error,result_dtype=None if expected is None else expected.dtype.str,
                calc_shape=None if captured.get('calc')is None else captured['calc'].shape,
                calc_strides=None if captured.get('calc')is None else captured['calc'].strides,
                powers_strides=None if captured.get('powers')is None else captured['powers'].strides,
                bound=None if bound is None else bound.tolist()))
    assert not any(n=='slimcv'or n.startswith('slimcv.')for n in sys.modules)
    (args.output/'summary.json').write_text(json.dumps(dict(cases=len(summary),returns=sum(r['error']is None for r in summary),errors=sum(r['error']is not None for r in summary),rows=summary),indent=2))
    print('original-only48 PASS',flush=True)
if __name__=='__main__':main()
