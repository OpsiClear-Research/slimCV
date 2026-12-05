// Relocated installed-header staged APIs only: no Python or source includes.
#include <slimcv/regular_seeds.hpp>
#include <slimcv/unique_rows.hpp>
#include <slimcv/label_points.hpp>
#include <slimcv/map_array.hpp>
#include <slimcv/level_set.hpp>
#include <slimcv/compare_images.hpp>
#include <slimcv/uniform_filter.hpp>
#include <slimcv/profile_line.hpp>
#include <slimcv/montage.hpp>
#include <slimcv/rolling_ball_kernels.hpp>
#include <slimcv/approximate_polygon.hpp>
#include <slimcv/subdivide_polygon.hpp>
#include <slimcv/image.hpp>
#include <array>
#include <cfenv>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace slimcv;
using namespace slimcv::detail;
namespace {
void check(bool value){if(!value)throw std::runtime_error("installed recent primitive mismatch");}
void stages(int workers){
    const auto global=get_num_threads(),rounding=std::fegetround(),flags=std::fetestexcept(FE_ALL_EXCEPT);
    const double polygon_points[]={0.,0.,1.,1.,0.,2.};
    const ApproximatePolygonInput polygon{polygon_points,3,2,1};
    std::array<std::uint8_t,3> polygon_keep{};std::array<double,3> polygon_distances{};
    check(approximate_polygon_select(polygon,1.,polygon_keep.data(),polygon_distances.data(),workers));
    check((polygon_keep==std::array<std::uint8_t,3>{1,0,1}));
    check(approximate_polygon_select(polygon,0.5,polygon_keep.data(),polygon_distances.data(),workers));
    check((polygon_keep==std::array<std::uint8_t,3>{1,1,1}));
    const double subdivision_points[]={0.,0.,4.,4.,8.,0.};
    std::array<double,8> subdivision{};
    check(subdivide_polygon_into({subdivision_points,3,2,1},2,false,false,subdivision.data(),workers));
    check((subdivision==std::array<double,8>{1.,1.,3.,3.,5.,3.,7.,1.}));
    const RegularSeedsAxis grid_axes[]={{0,2,2,3},{1,1,2,1}};
    const RegularSeedsGrid grid{grid_axes,2,4,12};std::array<std::uint32_t,12> seeds;
    seeds.fill(99);regular_seeds_assign(grid,seeds.data(),RegularSeedsType::u32,workers);
    check((seeds==std::array<std::uint32_t,12>{99,1,2,99,99,99,99,3,4,99,99,99}));
    regular_seeds_into(grid,seeds.data(),RegularSeedsType::u32,workers);
    check((seeds==std::array<std::uint32_t,12>{0,1,2,0,0,0,0,3,4,0,0,0}));

    const unsigned char rows[]={2,0,1,0,2,0,0,4};std::array<std::int64_t,4> indices{};
    check(unique_rows_indices({rows,4,2},indices.data(),workers)==3);
    check(indices[0]==3&&indices[1]==1&&indices[2]==0);

    const std::int64_t row[]={0,1,0},column[]={1,2,1};const std::int64_t* axes[]={row,column};
    const std::ptrdiff_t axis_strides[]={8,8};const std::size_t dimensions[]={2,3};
    std::array<std::uint64_t,6> labels{};
    check(label_points_into({axes,axis_strides,dimensions,2,3,6},labels.data(),workers));
    check((labels==std::array<std::uint64_t,6>{0,3,0,0,0,2}));
    const std::int64_t invalid[]={2};const std::int64_t* bad_axes[]={invalid,column};
    std::array<std::uint64_t,6> discarded{};
    check(!label_points_into({bad_axes,axis_strides,dimensions,2,1,6},discarded.data(),workers));
    // Refused output stays private and is never consumed.

    const std::uint64_t input[]={1,2,9,1},keys[]={1,1,2};
    const std::uint16_t values[]={3,7,9};std::array<std::uint16_t,4> mapped{};
    map_array_into({input,4,keys,values,3,2,64,2},{mapped.data(),2},workers);
    check((mapped==std::array<std::uint16_t,4>{7,9,0,7}));

    const std::size_t shape[]={3,3};const LevelSetShape level{shape,2,9};
    std::array<std::int8_t,9> checker{},disk{};
    checkerboard_level_set_into(level,1,checker.data(),workers);
    check((checker==std::array<std::int8_t,9>{0,1,0,1,0,1,0,1,0}));
    const std::int64_t center[]={1,1};check(disk_level_set_geometry_admissible(level,center,1.));
    check(disk_level_set_into(level,center,1.,disk.data(),workers));
    check((disk==std::array<std::int8_t,9>{0,0,0,0,1,0,0,0,0}));

    const float first[]={1,2,3,4},second[]={4,2,1,0};std::array<float,4> comparison{};
    const CompareInput a{first,PixelType::float32},b{second,PixelType::float32};
    check(compare_images_into(a,b,comparison.data(),4,CompareMethod::diff,{},workers));
    check((comparison==std::array<float,4>{3,0,2,4}));
    check(compare_images_into(a,b,comparison.data(),4,CompareMethod::blend,{},workers));
    check((comparison==std::array<float,4>{2.5f,2,2,2}));
    check(compare_images_into(a,b,comparison.data(),4,CompareMethod::checkerboard,{2,2,1,1,2,2},workers));
    check((comparison==std::array<float,4>{1,2,1,4}));
    const float nonfinite[]={std::numeric_limits<float>::infinity()};std::array<float,1> scratch{};
    check(!compare_images_into({nonfinite,PixelType::float32},a,scratch.data(),1,CompareMethod::diff,{},workers));

    const double constant[]={7,7,7,7,7,7};std::array<double,6> filtered{};
    check(uniform_filter1d_into(constant,filtered.data(),PixelType::float64,{2,3},1,3,workers));
    check((filtered==std::array<double,6>{7,7,7,7,7,7}));

    const double line_rows[]={0,2},line_cols[]={1,3};std::array<double,12> coordinates{};
    check(profile_coordinates_into(line_rows,line_cols,2,3,1.,2.,coordinates.data(),workers));
    check((coordinates==std::array<double,12>{-1,0,1,1,2,3,-1,1,3,1,3,5}));
    const double plane[]={1,2,3,4,5,6};const double points[]={0,1,0,2};std::array<double,2> sampled{};
    check(profile_sample({plane,PixelType::float64,2,3},points,2,sampled.data(),0,GaussianBorder::nearest,0.,workers));
    check((sampled==std::array<double,2>{1,6}));
    const unsigned char tiles[]={1,2,3,4,5,6,7,8},fill[]={9,10};
    std::array<unsigned char,42> montage{},expected_montage{};
    for(std::size_t i=0;i<expected_montage.size();++i)expected_montage[i]=fill[i%2];
    const unsigned char tile_order[]={3,4,1,2,7,8,5,6};
    const std::size_t montage_columns[]={1,2,4,5};
    for(std::size_t pixel=0;pixel<4;++pixel)
        for(std::size_t channel=0;channel<2;++channel)
            expected_montage[(7+montage_columns[pixel])*2+channel]=tile_order[pixel*2+channel];
    montage_into({tiles+2,{2,1,2,2},{4,4,-2,1},1},{1,2,1},fill,{montage.data(),3,7},workers);
    check(montage==expected_montage);

    const double axis[]={-1,0,1};
    const RollingAxis kernel_axes[]={{axis,3,1.},{axis,3,1.}};
    const RollingGrid kernel_grid{kernel_axes,2,9};
    const auto infinity=std::numeric_limits<double>::infinity();
    std::array<double,9> kernel{};
    check(ball_kernel_into(kernel_grid,1.,1.,kernel.data(),workers));
    check((kernel==std::array<double,9>{infinity,0,infinity,0,1,0,infinity,0,infinity}));
    check(ellipsoid_kernel_into(kernel_grid,2.,kernel.data(),workers));
    check((kernel==std::array<double,9>{infinity,0,infinity,0,2,0,infinity,0,infinity}));
    check(!ellipsoid_kernel_into(kernel_grid,infinity,kernel.data(),workers));

    check(get_num_threads()==global&&std::fegetround()==rounding&&std::fetestexcept(FE_ALL_EXCEPT)==flags);
}
}
int main(){
    check(get_num_threads()==1);stages(1);
#ifdef _OPENMP
    set_num_threads(4);stages(get_num_threads());
#endif
    set_num_threads(1);check(get_num_threads()==1);
    std::cout<<"installed recent prepared primitives PASS avx2="<<has_avx2()<<" workers=1\n";
}
