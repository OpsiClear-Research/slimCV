#include "slimcv/reconstruction.hpp"
#include "slimcv/image.hpp"
#include "native_worker_team.hpp"
#include <algorithm>
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using namespace slimcv;
namespace {
std::size_t assertions=0;
void check(bool condition,const char* message){++assertions;if(!condition)throw std::runtime_error(message);}
struct Reader {
    std::ifstream f;
    explicit Reader(const char* path):f(path,std::ios::binary){if(!f)throw std::runtime_error("golden file unavailable");}
    std::uint64_t integer(unsigned n){std::uint64_t x=0;for(unsigned i=0;i<n;++i){char c;if(!f.get(c))throw std::runtime_error("truncated golden file");x|=std::uint64_t(static_cast<unsigned char>(c))<<(8*i);}return x;}
    std::vector<unsigned char> bytes(){auto n=integer(8);check(n<(1u<<24),"oversized golden field");std::vector<unsigned char>b(static_cast<std::size_t>(n));if(n&&!f.read(reinterpret_cast<char*>(b.data()),std::streamsize(n)))throw std::runtime_error("truncated golden bytes");return b;}
};
std::size_t itemsize(ReconstructionType t){switch(t){case ReconstructionType::boolean:case ReconstructionType::uint8:case ReconstructionType::int8:return 1;case ReconstructionType::uint16:case ReconstructionType::int16:case ReconstructionType::float16:return 2;case ReconstructionType::uint32:case ReconstructionType::int32:case ReconstructionType::float32:return 4;default:return 8;}}
struct Array {
    ReconstructionType type=ReconstructionType::float64;bool swapped=false;
    std::vector<std::size_t> shape;std::vector<std::ptrdiff_t> strides;std::vector<unsigned char> storage;std::size_t origin=0;
    ReconstructionView view()const{return {storage.data()+origin,storage.data(),storage.size(),{shape.data(),shape.size()},{strides.data(),strides.size()},type,swapped};}
    std::size_t count()const{std::size_t n=1;for(auto d:shape)n*=d;return n;}
    void allocate(const std::vector<unsigned char>& logical,bool unaligned) {
        std::size_t lo=0,hi=0;for(std::size_t d=0;d<shape.size();++d){auto delta=strides[d]*std::ptrdiff_t(shape[d]-1);if(delta<0)lo+=std::size_t(-delta);else hi+=std::size_t(delta);}
        origin=lo+(unaligned ? 1 : 16);storage.assign(origin+hi+itemsize(type)+16,0x5a);
        check(logical.size()==count()*itemsize(type),"golden logical bytes mismatch");
        for(std::size_t i=0;i<count();++i){auto index=i;std::ptrdiff_t off=0;for(auto d=shape.size();d-->0;){auto c=index%shape[d];index/=shape[d];off+=std::ptrdiff_t(c)*strides[d];}std::memcpy(storage.data()+origin+off,logical.data()+i*itemsize(type),itemsize(type));}
    }
};
Array array(Reader& r) {
    Array a;a.type=static_cast<ReconstructionType>(r.integer(4));auto rank=r.integer(4);check(rank<=32,"invalid golden rank");a.swapped=r.integer(4)!=0;bool unaligned=r.integer(4)!=0;
    a.shape.resize(static_cast<std::size_t>(rank));a.strides.resize(static_cast<std::size_t>(rank));for(auto& x:a.shape)x=std::size_t(r.integer(8));for(auto& x:a.strides){auto u=r.integer(8);std::int64_t s;std::memcpy(&s,&u,8);x=std::ptrdiff_t(s);}a.allocate(r.bytes(),unaligned);return a;
}
struct Case {std::string id;Array seed,mask,fp;std::vector<std::size_t> offset;ReconstructionMethod method;ReconstructionZero zero;std::vector<unsigned char> expected;};
Case read_case(Reader& r) {
    Case c;auto id=r.bytes();c.id.assign(id.begin(),id.end());c.seed=array(r);c.mask=array(r);auto rank=std::size_t(r.integer(4));check(rank==c.seed.shape.size(),"footprint rank mismatch");c.fp.type=ReconstructionType::boolean;c.fp.shape.resize(rank);c.offset.resize(rank);for(auto& x:c.fp.shape)x=std::size_t(r.integer(8));for(auto& x:c.offset)x=std::size_t(r.integer(8));c.fp.strides.resize(rank);std::size_t step=1;for(auto d=rank;d-->0;){c.fp.strides[d]=std::ptrdiff_t(step);step*=c.fp.shape[d];}c.fp.allocate(r.bytes(),false);c.method=static_cast<ReconstructionMethod>(r.integer(4));c.zero.supplied=r.integer(4)!=0;c.zero.negative=r.integer(4)!=0;c.expected=r.bytes();return c;
}
template<class T> struct Buffers {
    std::vector<T> out,mask;std::vector<std::size_t> to,from,queue,pos,heads;std::vector<std::ptrdiff_t> neighbors;
    static constexpr std::size_t marker=0x12345678;
    explicit Buffers(const ReconstructionRequirements& r):out(r.padded_samples+2,T(123.25)),mask(r.samples+2,T(123.25)),to(r.samples+2,marker),from(r.padded_samples+2,marker),queue(r.samples+2,marker),pos(r.samples+2,marker),heads(r.bucket_heads+2,marker),neighbors(r.neighbor_capacity+2,std::ptrdiff_t(marker)){}
    ReconstructionBuffers get(){return {{reinterpret_cast<unsigned char*>(out.data()+1),(out.size()-2)*sizeof(T)},{reinterpret_cast<unsigned char*>(mask.data()+1),(mask.size()-2)*sizeof(T)},{to.data()+1,to.size()-2},{from.data()+1,from.size()-2},{queue.data()+1,queue.size()-2},{pos.data()+1,pos.size()-2},{heads.data()+1,heads.size()-2},{neighbors.data()+1,neighbors.size()-2}};}
    void canaries()const{check(out.front()==T(123.25)&&out.back()==T(123.25)&&mask.front()==T(123.25)&&mask.back()==T(123.25),"floating canary changed");for(const auto* a:{&to,&from,&queue,&pos,&heads})check(a->front()==marker&&a->back()==marker,"index canary changed");check(neighbors.front()==std::ptrdiff_t(marker)&&neighbors.back()==std::ptrdiff_t(marker),"neighbor canary changed");}
    bool untouched()const{auto same=[](const auto& v,const auto& x){return std::all_of(v.begin(),v.end(),[&](auto y){return y==x;});};return same(out,T(123.25))&&same(mask,T(123.25))&&same(to,marker)&&same(from,marker)&&same(queue,marker)&&same(pos,marker)&&same(heads,marker)&&same(neighbors,std::ptrdiff_t(marker));}
};
template<class T> void run_case(const Case& c,ReconstructionQueue queue) {
    auto f=ReconstructionFootprint{c.fp.view(),{c.offset.data(),c.offset.size()}};auto r=reconstruction_requirements(c.seed.view(),c.mask.view(),f,queue);Buffers<T>b(r);auto seed=c.seed.storage,mask=c.mask.storage,fp=c.fp.storage;
    auto info=reconstruction_into(c.seed.view(),c.mask.view(),f,c.method,b.get(),c.zero,queue);
    check(info.queue==r.queue,"queue dispatch mismatch");check(!info.parallel_flood,"dependent flood falsely parallel");check(c.expected.size()==r.output_bytes,"expected owner bytes mismatch");
    if(std::memcmp(b.out.data()+1,c.expected.data(),c.expected.size())!=0)throw std::runtime_error("source output mismatch: "+c.id);
    for(std::size_t i=0;i<r.samples;++i) {
        auto index=i;
        std::size_t padded=0,pitch=1;
        for(auto d=c.seed.shape.size();d-->0;) {
            padded+=(index%c.seed.shape[d]+c.offset[d])*pitch;
            index/=c.seed.shape[d];
            pitch*=c.seed.shape[d]+c.fp.shape[d]-1;
        }
        check(b.to[i+1]==padded && b.from[padded+1]==i,"incorrect interior index mapping");
    }
    const auto halo=std::count(b.from.begin()+1,b.from.end()-1,std::numeric_limits<std::size_t>::max());
    check(std::size_t(halo)==r.padded_samples-r.samples,"incorrect halo index mapping");
    ++assertions;b.canaries();check(c.seed.storage==seed&&c.mask.storage==mask&&c.fp.storage==fp,"input mutated");
    if(queue==ReconstructionQueue::automatic && c.zero.supplied) {
        Buffers<T> rejected(r);bool caught=false;
        try{reconstruction_into(c.seed.view(),c.mask.view(),f,c.method,rejected.get(),{},queue);}catch(const std::domain_error&){caught=true;}
        check(caught&&rejected.untouched(),"missing zero profile wrote storage");
    }
    if(queue==ReconstructionQueue::automatic) {
        Buffers<T> bad(r);auto spans=bad.get();spans.mask.data=spans.output.data;bool rejected=false;
        try{reconstruction_into(c.seed.view(),c.mask.view(),f,c.method,spans,c.zero,queue);}catch(const std::invalid_argument&){rejected=true;}
        check(rejected&&bad.untouched(),"alias rejection wrote storage");
    }
}
Array typed_double(std::size_t h,std::size_t w,double fill) {
    Array a;a.shape={h,w};a.strides={std::ptrdiff_t(w*8),8};a.type=ReconstructionType::float64;std::vector<double>x(h*w,fill);std::vector<unsigned char>b(x.size()*8);std::memcpy(b.data(),x.data(),b.size());a.allocate(b,false);return a;
}

template<class T> Array unaligned_grid(std::size_t columns,const std::vector<T>& values) {
    Array a;
    a.type=sizeof(T)==4 ? ReconstructionType::float32 : ReconstructionType::float64;
    a.shape={values.size()/columns,columns};
    a.strides={std::ptrdiff_t(columns*sizeof(T)),std::ptrdiff_t(sizeof(T))};
    std::vector<unsigned char> bytes(values.size()*sizeof(T));
    std::memcpy(bytes.data(),values.data(),bytes.size());
    a.allocate(bytes,true);
    return a;
}
template<class T> void floating_fronts() {
    constexpr std::size_t rows=11,columns=9,n=rows*columns;
    Case c;
    c.fp.type=ReconstructionType::boolean;c.fp.shape={3,3};c.fp.strides={3,1};
    c.fp.allocate({1,1,1,1,0,1,1,1,1},false);c.offset={1,1};
    for(bool erosion:{false,true}) {
        c.method=erosion ? ReconstructionMethod::erosion : ReconstructionMethod::dilation;
        const T sign=erosion ? T(-1) : T(1);
        const auto verify=[&](const char* id,const std::vector<T>& seed,const std::vector<T>& mask,
                              const std::vector<T>& expected,T pad,ReconstructionZero zero={}) {
            c.id=id;c.zero=zero;c.seed=unaligned_grid(columns,seed);c.mask=unaligned_grid(columns,mask);
            std::vector<T> owner((rows+2)*(columns+2),pad);
            for(std::size_t r=0;r<rows;++r)
                std::copy_n(expected.data()+r*columns,columns,owner.data()+(r+1)*(columns+2)+1);
            c.expected.resize(owner.size()*sizeof(T));
            std::memcpy(c.expected.data(),owner.data(),c.expected.size());
            run_case<T>(c,ReconstructionQueue::automatic);
            run_case<T>(c,ReconstructionQueue::indexed_heap);
            run_case<T>(c,sizeof(T)==4 ? ReconstructionQueue::radix32 : ReconstructionQueue::radix64);
        };
        std::vector<T> seed(n),mask(n);
        for(std::size_t i=0;i<n;++i)seed[i]=sign*T(1+i%11);
        verify("equal operands",seed,seed,seed,sign);
        seed.assign(n,sign);seed.front()=sign*T(9);
        mask.assign(n,sign*T(12));mask.back()=sign*T(9);
        verify("constant at inclusive mask bound",seed,mask,std::vector<T>(n,sign*T(9)),sign);

        // The marker must travel right, left, then right again. Two raster
        // passes alone leave the lower corridors short of their bounds.
        for(std::size_t r=0;r<rows;++r)for(std::size_t col=0;col<columns;++col) {
            const bool corridor=r%2==0 || col==(r%4==1 ? columns-1 : 0);
            mask[r*columns+col]=sign*(corridor ? T(9-r/2) : T(1));
        }
        verify("residual contour",seed,mask,mask,sign);
        // Both ends now leave residual sources. The stronger front reaches
        // the queued weaker source before it pops, changing its radix bucket.
        seed[(rows-1)*columns]=sign*T(6);
        for(auto& value:mask)if(value!=sign)value=sign*T(9);
        verify("active residual changes bucket",seed,mask,mask,sign);
        for(bool negative:{false,true}) {
            for(std::size_t i=0;i<n;++i){seed[i]=i%2 ? -T(0) : T(0);mask[i]=i%2 ? T(0) : -T(0);}
            const T zero=negative ? -T(0) : T(0);
            verify("canonical zero owner",seed,mask,std::vector<T>(n,zero),zero,{true,negative});
        }
    }
}

void floating_admission() {
    const auto nan=std::numeric_limits<double>::quiet_NaN();
    auto seed=unaligned_grid<double>(2,{nan,2.,1.,1.});
    auto mask=unaligned_grid<double>(2,{1.,1.,1.,1.});
    Array fp;fp.type=ReconstructionType::boolean;fp.shape={3,3};fp.strides={3,1};
    fp.allocate(std::vector<unsigned char>(9,1),false);
    const std::size_t center[]={1,1};
    const ReconstructionFootprint footprint{fp.view(),{center,2}};
    const auto dilation=ReconstructionMethod::dilation;
    const auto requirements=reconstruction_requirements(seed.view(),mask.view(),footprint);
    Buffers<double> guard(requirements);
    check(!reconstruction_ordered(seed.view(),mask.view(),dilation),"a NaN hid a later strict order violation");
    bool refused=false;
    try{reconstruction_into(seed.view(),mask.view(),footprint,dilation,guard.get());}
    catch(const std::domain_error&){refused=true;}
    check(refused && guard.untouched(),"nonfinite input must be rejected first");
    seed=unaligned_grid<double>(2,{2.,nan,1.,1.});
    refused=false;
    try{reconstruction_into(seed.view(),mask.view(),footprint,dilation,guard.get());}
    catch(const std::invalid_argument&){refused=true;}
    check(refused && guard.untouched(),"earlier strict ordering failure lost precedence");
    seed=unaligned_grid<double>(2,{nan,1.,1.,-0.});
    check(reconstruction_ordered(seed.view(),mask.view(),dilation),"NaN should pass the ordering predicate");
    check(reconstruction_negative_zero(seed.view(),mask.view()),"unaligned final negative zero was missed");

    for(int fault=0;fault<3;++fault) {
        auto spans=guard.get();
        if(fault==0)--spans.heads.size;
        if(fault==1)++spans.mask.data;
        if(fault==2)spans.position.data=spans.to_padded.data;
        refused=false;
        try{reconstruction_into(mask.view(),mask.view(),footprint,dilation,spans);}
        catch(const std::invalid_argument&){refused=true;}
        check(refused && guard.untouched(),"equal array bypassed a workspace guard");
    }
    const auto single=unaligned_grid<float>(2,{0.f,0.f,0.f,0.f});
    Buffers<float> conversion(reconstruction_requirements(seed.view(),single.view(),footprint));
    for(double invalid:{-std::numeric_limits<double>::max(),-std::numeric_limits<double>::denorm_min()}) {
        seed=unaligned_grid<double>(2,{0.,0.,0.,invalid});
        refused=false;
        try{reconstruction_into(seed.view(),single.view(),footprint,dilation,conversion.get());}
        catch(const std::domain_error& error) {
            const auto expected=invalid==-std::numeric_limits<double>::max()
                ? "reconstruction conversion exceeds finite output domain" : "reconstruction conversion requires FP provider";
            refused=std::string(error.what())==expected;
        }
        check(refused && conversion.untouched(),"mixed precision conversion guard or precedence failed");
    }
}

void descriptor_alias_guards() {
    const double seed_value=2.,mask_value=3.;const unsigned char footprint_value=1;
    ReconstructionView seed{&seed_value,&seed_value,sizeof(seed_value),{},{},ReconstructionType::float64,false};
    ReconstructionView mask{&mask_value,&mask_value,sizeof(mask_value),{},{},ReconstructionType::float64,false};
    ReconstructionFootprint footprint{{&footprint_value,&footprint_value,sizeof(footprint_value),{},{},ReconstructionType::boolean,false},{}};
    const auto requested=ReconstructionQueue::indexed_heap;
    const auto requirements=reconstruction_requirements(seed,mask,footprint,requested);
    check(requirements.samples==1&&requirements.padded_samples==1,"descriptor guard fixture is not one sample");
    for(unsigned target=0;target<4;++target) {
        Buffers<double> storage(requirements);auto spans=storage.get();
        // Alias a size_t field used only before the first workspace write.
        // Even if the guard regresses, this one-sample case cannot corrupt a
        // later-dereferenced pointer or violate typed-store alignment/aliasing.
        std::size_t* field=target==0 ? &seed.allocation_bytes : target==1 ? &mask.allocation_bytes
            : target==2 ? &footprint.values.allocation_bytes : &spans.heads.size;
        spans.from_padded={field,1};
        unsigned char seed_before[sizeof(seed)],mask_before[sizeof(mask)];
        unsigned char footprint_before[sizeof(footprint)],spans_before[sizeof(spans)];
        std::memcpy(seed_before,&seed,sizeof(seed));std::memcpy(mask_before,&mask,sizeof(mask));
        std::memcpy(footprint_before,&footprint,sizeof(footprint));std::memcpy(spans_before,&spans,sizeof(spans));
        bool rejected=false;
        try{reconstruction_into(seed,mask,footprint,ReconstructionMethod::dilation,spans,{},requested);}
        catch(const std::invalid_argument&){rejected=true;}
        check(rejected,"descriptor alias was not rejected");
        check(storage.untouched(),"descriptor alias rejection wrote workspace");
        check(std::memcmp(seed_before,&seed,sizeof(seed))==0,"descriptor alias changed seed descriptor");
        check(std::memcmp(mask_before,&mask,sizeof(mask))==0,"descriptor alias changed mask descriptor");
        check(std::memcmp(footprint_before,&footprint,sizeof(footprint))==0,"descriptor alias changed footprint descriptor");
        check(std::memcmp(spans_before,&spans,sizeof(spans))==0,"descriptor alias changed workspace descriptor");
        check(seed_value==2.&&mask_value==3.&&footprint_value==1,"descriptor alias changed input pixels");
    }
    Buffers<double> control(requirements);
    reconstruction_into(seed,mask,footprint,ReconstructionMethod::dilation,control.get(),{},requested);
    check(control.out[1]==seed_value&&control.mask[1]==mask_value,"disjoint descriptor control failed");
    control.canaries();
}
template<class T> Array integer_image(std::size_t h,std::size_t w,T fill,ReconstructionType type) {
    Array a;a.type=type;a.shape={h,w};a.strides={std::ptrdiff_t(w*sizeof(T)),std::ptrdiff_t(sizeof(T))};std::vector<T> x(h*w,fill);std::vector<unsigned char> b(x.size()*sizeof(T));std::memcpy(b.data(),x.data(),b.size());a.allocate(b,false);return a;
}
void integer_fronts() {
    for(bool wide:{false,true})for(bool erosion:{false,true}) {
        auto type=wide ? ReconstructionType::uint16 : ReconstructionType::uint8;
        Array seed=wide ? integer_image<std::uint16_t>(257,259,erosion ? 65535 : 0,type) : integer_image<std::uint8_t>(257,259,erosion ? 255 : 0,type);
        Array mask=wide ? integer_image<std::uint16_t>(257,259,erosion ? 0 : 65535,type) : integer_image<std::uint8_t>(257,259,erosion ? 0 : 255,type);
        if(wide){std::uint16_t marker=erosion ? 37 : 60000;std::memcpy(seed.storage.data()+seed.origin,&marker,2);}else seed.storage[seed.origin]=erosion ? 7 : 231;
        Array fp;fp.type=ReconstructionType::boolean;fp.shape={3,3};fp.strides={3,1};fp.allocate(std::vector<unsigned char>(9,1),false);std::vector<std::size_t> offset{1,1};auto footprint=ReconstructionFootprint{fp.view(),{offset.data(),2}};
        for(auto queue:{ReconstructionQueue::automatic,ReconstructionQueue::indexed_heap,ReconstructionQueue::radix64}) {
            auto r=reconstruction_requirements(seed.view(),mask.view(),footprint,queue);Buffers<double>b(r);auto result=reconstruction_into(seed.view(),mask.view(),footprint,erosion ? ReconstructionMethod::erosion : ReconstructionMethod::dilation,b.get(),{},queue);
            const double expected=wide ? (erosion ? 37 : 60000) : (erosion ? 7 : 231);
            for(std::size_t i=0;i<seed.count();++i)check(b.out[b.to[i+1]+1]==expected,"integer front failed");
            if(queue==ReconstructionQueue::automatic)check(result.queue==(wide ? ReconstructionQueue::bucket16 : ReconstructionQueue::bucket8),"integer bucket not used");
            b.canaries();
        }
    }
}
void large_and_guards(int workers) {
    Case c;c.id="large-directed-front";c.seed=typed_double(257,259,0);c.mask=typed_double(257,259,10);double nine=9;std::memcpy(c.seed.storage.data()+c.seed.origin,&nine,8);c.fp.type=ReconstructionType::boolean;c.fp.shape={3,3};c.fp.strides={3,1};c.fp.allocate(std::vector<unsigned char>(9,1),false);c.offset={1,1};c.method=ReconstructionMethod::dilation;
    auto fp=ReconstructionFootprint{c.fp.view(),{c.offset.data(),2}};auto r=reconstruction_requirements(c.seed.view(),c.mask.view(),fp);Buffers<double>b(r);auto info=reconstruction_into(c.seed.view(),c.mask.view(),fp,c.method,b.get());
    for(std::size_t i=0;i<c.seed.count();++i)check(b.out[b.to[i+1]+1]==9,"large front failed");
#ifdef _OPENMP
    check(native_test::matches_worker_team(info.preprocessing_workers,workers),"actual preparation team mismatch");
#else
    (void)workers;check(info.preprocessing_workers==1,"portable preprocessing team mismatch");
#endif
    b.canaries();
    Buffers<double> rejected(r);auto original=c.seed.storage;double nan=std::numeric_limits<double>::quiet_NaN();std::memcpy(c.seed.storage.data()+c.seed.origin,&nan,8);bool caught=false;
    try{reconstruction_into(c.seed.view(),c.mask.view(),fp,c.method,rejected.get());}catch(const std::domain_error&){caught=true;}
    check(caught&&rejected.untouched(),"nonfinite guard wrote storage");c.seed.storage=original;
    auto round=std::fegetround();std::fesetround(FE_DOWNWARD);caught=false;try{reconstruction_into(c.seed.view(),c.mask.view(),fp,c.method,rejected.get());}catch(const std::domain_error&){caught=true;}
    check(caught&&rejected.untouched()&&std::fegetround()==FE_DOWNWARD,"rounding guard failed restoration");std::fesetround(round);
}
}
int main(int argc,char** argv) {
    try {
        check(get_num_threads()==1,"global default is not1");check(argc>=2,"golden files required");std::size_t source_cases=0;
        for(int workers:{1,4}) {
#ifndef _OPENMP
            if(workers==4){bool rejected=false;try{set_num_threads(4);}catch(const std::invalid_argument&){rejected=true;}check(rejected&&get_num_threads()==1,"portable worker4 not rejected");continue;}
#endif
            set_num_threads(workers);
            for(int arg=1;arg<argc;++arg){Reader input(argv[arg]);char magic[8];input.f.read(magic,8);check(std::memcmp(magic,"RECON01\0",8)==0,"invalid golden schema");auto count=input.integer(4);check(count==259,"incomplete numerical corpus");for(std::size_t i=0;i<count;++i){auto c=read_case(input);auto type=c.mask.type;bool single=type==ReconstructionType::float16||type==ReconstructionType::float32;if(single){run_case<float>(c,ReconstructionQueue::automatic);run_case<float>(c,ReconstructionQueue::indexed_heap);}else{run_case<double>(c,ReconstructionQueue::automatic);run_case<double>(c,ReconstructionQueue::indexed_heap);}++source_cases;}check(input.f.peek()==std::char_traits<char>::eof(),"trailing golden data");}
            descriptor_alias_guards();large_and_guards(workers);integer_fronts();
            floating_fronts<float>();floating_fronts<double>();floating_admission();
        }
        set_num_threads(1);std::cout<<"PASS assertions="<<assertions<<" source_projections="<<source_cases<<" avx2="<<has_avx2()<<"\n";
    }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<" assertions="<<assertions<<"\n";return 1;}
}
