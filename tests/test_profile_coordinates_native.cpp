#include "resample_detail.hpp"
#include "execution.hpp"
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using namespace slimcv;
using slimcv::detail::profile_coordinates_into;
namespace {
std::size_t checks=0;std::ofstream journal;
void check(bool value){++checks;if(!value)std::fprintf(stderr,"coordinate check %zu failed\n",checks);assert(value);}
double word(std::uint64_t bits){double value;std::memcpy(&value,&bits,8);return value;}

struct CoordinateCase {
    std::string id;
    std::size_t length, width, row, col, result;
    std::uint64_t row_width, col_width;
};

struct CoordinateFixture {
    std::vector<CoordinateCase> cases;
    std::vector<std::uint64_t> words;
};

template<class UInt>
UInt read_le(std::istream& input) {
    unsigned char bytes[sizeof(UInt)];
    input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
    if (!input) throw std::runtime_error("Truncated profile coordinate fixture");
    UInt value = 0;
    for (std::size_t i = 0; i < sizeof(UInt); ++i)
        value |= static_cast<UInt>(bytes[i]) << (8 * i);
    return value;
}

CoordinateFixture load_fixture(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open profile coordinate fixture " + path.string());

    // SCVPC001, u32 case count, u32 word count. All integers are little-endian.
    // Each case has a u8 byte length, ID bytes, five u32 fields, and two u64
    // width words in CoordinateCase order. The raw u64 coordinate words follow.
    char magic[8];
    if (!input.read(magic, sizeof(magic)) || std::memcmp(magic, "SCVPC001", 8) != 0)
        throw std::runtime_error("Invalid profile coordinate fixture signature");
    const auto case_count = read_le<std::uint32_t>(input);
    const auto word_count = read_le<std::uint32_t>(input);
    if (!case_count) throw std::runtime_error("Empty profile coordinate fixture");

    CoordinateFixture fixture;
    for (std::uint32_t i = 0; i < case_count; ++i) {
        std::string id(read_le<std::uint8_t>(input), '\0');
        input.read(id.data(), id.size());
        CoordinateCase saved{id, read_le<std::uint32_t>(input), read_le<std::uint32_t>(input),
                             read_le<std::uint32_t>(input), read_le<std::uint32_t>(input),
                             read_le<std::uint32_t>(input), read_le<std::uint64_t>(input),
                             read_le<std::uint64_t>(input)};
        if (!saved.width || !saved.length || saved.row > word_count || saved.col > word_count ||
            saved.length > word_count - saved.row || saved.length > word_count - saved.col ||
            saved.result > word_count || saved.length > (word_count - saved.result) / saved.width / 2)
            throw std::runtime_error("Invalid coordinate word range for " + id);
        fixture.cases.push_back(saved);
    }
    for (std::uint32_t i = 0; i < word_count; ++i)
        fixture.words.push_back(read_le<std::uint64_t>(input));
    if (input.peek() != std::istream::traits_type::eof())
        throw std::runtime_error("Trailing data in profile coordinate fixture");
    return fixture;
}

void goldens(int workers, const CoordinateFixture& fixture){
    const auto* coordinate_words = fixture.words.data();
    for(const auto& saved:fixture.cases){
        std::vector<double> rows(saved.length),cols(saved.length);
        std::memcpy(rows.data(),coordinate_words+saved.row,rows.size()*8);
        std::memcpy(cols.data(),coordinate_words+saved.col,cols.size()*8);
        const auto before_rows=rows,before_cols=cols;
        const auto count=2*saved.length*saved.width;
        std::vector<double> output(count+2,-777.);
        std::feclearexcept(FE_ALL_EXCEPT);std::feraiseexcept(FE_DIVBYZERO);
        const bool accepted=profile_coordinates_into(rows.data(),cols.data(),saved.length,saved.width,
            word(saved.row_width),word(saved.col_width),output.data()+1,workers);
        if(!accepted)std::fprintf(stderr,"refused golden %s\n",saved.id.c_str());
        check(accepted);check(std::fetestexcept(FE_ALL_EXCEPT)==FE_DIVBYZERO);
        check(output.front()==-777.&&output.back()==-777.);
        check(std::memcmp(output.data()+1,coordinate_words+saved.result,count*8)==0);
        check(std::memcmp(rows.data(),before_rows.data(),rows.size()*8)==0);
        check(std::memcmp(cols.data(),before_cols.data(),cols.size()*8)==0);
        journal.write(reinterpret_cast<const char*>(output.data()+1),std::streamsize(count*8));
    }
}
void tails_and_workers(int workers){
    // Exact dyadic/integer geometry independent of the implementation formula.
    for(std::size_t width:{1u,2u,3u,4u,5u,7u,8u,9u,15u,16u,17u,31u,32u,33u,65u}){
        const std::size_t length=width==33?8193:17;
        std::vector<double> rows(length),cols(length),output(2*length*width+2,-777.);
        for(std::size_t i=0;i<length;++i){rows[i]=double(i*2);cols[i]=double(i*3);}
        const double radius=double(width-1)/2.;
        std::feclearexcept(FE_ALL_EXCEPT);std::feraiseexcept(FE_DIVBYZERO);
        check(profile_coordinates_into(rows.data(),cols.data(),length,width,radius,-radius,output.data()+1,workers));
        check(std::fetestexcept(FE_ALL_EXCEPT)==FE_DIVBYZERO);
        check(output.front()==-777.&&output.back()==-777.);
        for(std::size_t i=0;i<length;++i)for(std::size_t j=0;j<width;++j){
            check(output[1+i*width+j]==rows[i]-radius+double(j));
            check(output[1+(length+i)*width+j]==cols[i]+radius-double(j));
        }
        journal.write(reinterpret_cast<const char*>(output.data()+1),std::streamsize((output.size()-2)*8));
    }
}
void refusal(int workers){
    double rows[2]={0.,1.},cols[2]={0.,1.};std::vector<double> output(134,-777.);
    auto rejected=[&](double radius){
        std::feclearexcept(FE_ALL_EXCEPT);std::feraiseexcept(FE_DIVBYZERO);
        check(!profile_coordinates_into(rows,cols,2,33,radius,0.,output.data()+1,workers));
        check(std::fetestexcept(FE_ALL_EXCEPT)==FE_DIVBYZERO);
        check(output.front()==-777.&&output.back()==-777.);
    };
    for(auto bits:{UINT64_C(0x7ff0000000000000),UINT64_C(0xfff0000000000000),
                   UINT64_C(0x7ff8000000000001),UINT64_C(0x7ff0000000000001)}){
        rows[1]=word(bits);rejected(1.);rows[1]=1.;rejected(word(bits));
    }
    // The source zero-step branch is required, but an actual underflow asks
    // the literal NumPy route to produce its own warning/error/callback.
    rejected(std::numeric_limits<double>::denorm_min());
    rejected(std::numeric_limits<double>::max());
    auto rounding=std::fegetround();check(std::fesetround(FE_DOWNWARD)==0);
    rejected(1.);check(std::fegetround()==FE_DOWNWARD);check(std::fesetround(rounding)==0);
    rows[1]=1.;check(!profile_coordinates_into(rows,cols,1,UINT64_C(9007199254740993),0.,0.,output.data()+1,workers));
}
void invalid_arguments(){
    double input=0.,output=0.;
    for(int workers:{0,1025}){
        bool threw=false;try{profile_coordinates_into(&input,&input,1,1,0.,0.,&output,workers);}
        catch(const std::invalid_argument&){threw=true;}check(threw);
    }
    for(int which=0;which<4;++which){
        bool threw=false;try{profile_coordinates_into(which==0?nullptr:&input,&input,which==1?0:1,which==2?0:1,0.,0.,which==3?nullptr:&output,1);}
        catch(const std::invalid_argument&){threw=true;}check(threw);
    }
    bool threw=false;try{profile_coordinates_into(&input,&input,std::numeric_limits<std::size_t>::max(),33,0.,0.,&output,1);}
    catch(const std::overflow_error&){threw=true;}check(threw);
#ifndef _OPENMP
    threw=false;try{profile_coordinates_into(&input,&input,1,1,0.,0.,&output,4);}
    catch(const std::invalid_argument&){threw=true;}check(threw);
#endif
}
}
int main(int argc,char** argv){
    check(argc==2 || argc==3);
    const std::filesystem::path relative = "fixtures/profile_coordinates_golden.bin";
    auto path = std::filesystem::path("tests") / relative;
    if (argc == 3) path = argv[2];
    else if (!std::filesystem::exists(path)) path = std::filesystem::path(__FILE__).parent_path() / relative;
    const auto fixture = load_fixture(path);
    journal.open(argv[1],std::ios::binary);check(bool(journal));check(get_num_threads()==1);
    for(int workers:{1,4}){
#ifndef _OPENMP
        if(workers!=1)continue;
#endif
        set_num_threads(workers);goldens(workers,fixture);tails_and_workers(workers);refusal(workers);
    }
    set_num_threads(1);invalid_arguments();check(get_num_threads()==1);
    std::cout<<checks<<" profile coordinate controls PASS avx2="<<has_avx2()<<" workers="<<get_num_threads()<<"\n";
}
