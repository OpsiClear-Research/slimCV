#include "bind_api_common.hpp"
#include "bind_pixel_type.hpp"
#include "color_detail.hpp"
#include "slimcv/alpha.hpp"
#include "slimcv/distance.hpp"
#include "slimcv/image.hpp"
#include "slimcv/label_color.hpp"
#include "slimcv/perceptual.hpp"
#include "slimcv/stain.hpp"

#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>
#include <numeric>
#include <string_view>

namespace nb = nanobind;
using namespace nb::literals;
namespace {
using namespace slimcv;
using namespace slimcv::bindings;

using Triple = std::array<double, 3>;
struct NamedColor { const char* name; Triple rgb; };
struct WhitePoint { const char* illuminant; const char* observer; Triple xyz; };
struct StainMatrix { const char* name; std::array<double, 9> values; };

// Reference color constants from scikit-image 0.26.0 (BSD-3-Clause).
constexpr NamedColor named_colors[] = {
    {"aliceblue", {0.941, 0.973, 1}},
    {"antiquewhite", {0.98, 0.922, 0.843}},
    {"aqua", {0, 1, 1}},
    {"aquamarine", {0.498, 1, 0.831}},
    {"azure", {0.941, 1, 1}},
    {"beige", {0.961, 0.961, 0.863}},
    {"bisque", {1, 0.894, 0.769}},
    {"black", {0, 0, 0}},
    {"blanchedalmond", {1, 0.922, 0.804}},
    {"blue", {0, 0, 1}},
    {"blueviolet", {0.541, 0.169, 0.886}},
    {"brown", {0.647, 0.165, 0.165}},
    {"burlywood", {0.871, 0.722, 0.529}},
    {"cadetblue", {0.373, 0.62, 0.627}},
    {"chartreuse", {0.498, 1, 0}},
    {"chocolate", {0.824, 0.412, 0.118}},
    {"coral", {1, 0.498, 0.314}},
    {"cornflowerblue", {0.392, 0.584, 0.929}},
    {"cornsilk", {1, 0.973, 0.863}},
    {"crimson", {0.863, 0.0784, 0.235}},
    {"cyan", {0, 1, 1}},
    {"darkblue", {0, 0, 0.545}},
    {"darkcyan", {0, 0.545, 0.545}},
    {"darkgoldenrod", {0.722, 0.525, 0.0431}},
    {"darkgray", {0.663, 0.663, 0.663}},
    {"darkgreen", {0, 0.392, 0}},
    {"darkgrey", {0.663, 0.663, 0.663}},
    {"darkkhaki", {0.741, 0.718, 0.42}},
    {"darkmagenta", {0.545, 0, 0.545}},
    {"darkolivegreen", {0.333, 0.42, 0.184}},
    {"darkorange", {1, 0.549, 0}},
    {"darkorchid", {0.6, 0.196, 0.8}},
    {"darkred", {0.545, 0, 0}},
    {"darksalmon", {0.914, 0.588, 0.478}},
    {"darkseagreen", {0.561, 0.737, 0.561}},
    {"darkslateblue", {0.282, 0.239, 0.545}},
    {"darkslategray", {0.184, 0.31, 0.31}},
    {"darkslategrey", {0.184, 0.31, 0.31}},
    {"darkturquoise", {0, 0.808, 0.82}},
    {"darkviolet", {0.58, 0, 0.827}},
    {"deeppink", {1, 0.0784, 0.576}},
    {"deepskyblue", {0, 0.749, 1}},
    {"dimgray", {0.412, 0.412, 0.412}},
    {"dimgrey", {0.412, 0.412, 0.412}},
    {"dodgerblue", {0.118, 0.565, 1}},
    {"firebrick", {0.698, 0.133, 0.133}},
    {"floralwhite", {1, 0.98, 0.941}},
    {"forestgreen", {0.133, 0.545, 0.133}},
    {"fuchsia", {1, 0, 1}},
    {"gainsboro", {0.863, 0.863, 0.863}},
    {"ghostwhite", {0.973, 0.973, 1}},
    {"gold", {1, 0.843, 0}},
    {"goldenrod", {0.855, 0.647, 0.125}},
    {"gray", {0.502, 0.502, 0.502}},
    {"green", {0, 0.502, 0}},
    {"greenyellow", {0.678, 1, 0.184}},
    {"grey", {0.502, 0.502, 0.502}},
    {"honeydew", {0.941, 1, 0.941}},
    {"hotpink", {1, 0.412, 0.706}},
    {"indianred", {0.804, 0.361, 0.361}},
    {"indigo", {0.294, 0, 0.51}},
    {"ivory", {1, 1, 0.941}},
    {"khaki", {0.941, 0.902, 0.549}},
    {"lavender", {0.902, 0.902, 0.98}},
    {"lavenderblush", {1, 0.941, 0.961}},
    {"lawngreen", {0.486, 0.988, 0}},
    {"lemonchiffon", {1, 0.98, 0.804}},
    {"lightblue", {0.678, 0.847, 0.902}},
    {"lightcoral", {0.941, 0.502, 0.502}},
    {"lightcyan", {0.878, 1, 1}},
    {"lightgoldenrodyellow", {0.98, 0.98, 0.824}},
    {"lightgray", {0.827, 0.827, 0.827}},
    {"lightgreen", {0.565, 0.933, 0.565}},
    {"lightgrey", {0.827, 0.827, 0.827}},
    {"lightpink", {1, 0.714, 0.757}},
    {"lightsalmon", {1, 0.627, 0.478}},
    {"lightseagreen", {0.125, 0.698, 0.667}},
    {"lightskyblue", {0.529, 0.808, 0.98}},
    {"lightslategray", {0.467, 0.533, 0.6}},
    {"lightslategrey", {0.467, 0.533, 0.6}},
    {"lightsteelblue", {0.69, 0.769, 0.871}},
    {"lightyellow", {1, 1, 0.878}},
    {"lime", {0, 1, 0}},
    {"limegreen", {0.196, 0.804, 0.196}},
    {"linen", {0.98, 0.941, 0.902}},
    {"magenta", {1, 0, 1}},
    {"maroon", {0.502, 0, 0}},
    {"mediumaquamarine", {0.4, 0.804, 0.667}},
    {"mediumblue", {0, 0, 0.804}},
    {"mediumorchid", {0.729, 0.333, 0.827}},
    {"mediumpurple", {0.576, 0.439, 0.859}},
    {"mediumseagreen", {0.235, 0.702, 0.443}},
    {"mediumslateblue", {0.482, 0.408, 0.933}},
    {"mediumspringgreen", {0, 0.98, 0.604}},
    {"mediumturquoise", {0.282, 0.82, 0.8}},
    {"mediumvioletred", {0.78, 0.0824, 0.522}},
    {"midnightblue", {0.098, 0.098, 0.439}},
    {"mintcream", {0.961, 1, 0.98}},
    {"mistyrose", {1, 0.894, 0.882}},
    {"moccasin", {1, 0.894, 0.71}},
    {"navajowhite", {1, 0.871, 0.678}},
    {"navy", {0, 0, 0.502}},
    {"oldlace", {0.992, 0.961, 0.902}},
    {"olive", {0.502, 0.502, 0}},
    {"olivedrab", {0.42, 0.557, 0.137}},
    {"orange", {1, 0.647, 0}},
    {"orangered", {1, 0.271, 0}},
    {"orchid", {0.855, 0.439, 0.839}},
    {"palegoldenrod", {0.933, 0.91, 0.667}},
    {"palegreen", {0.596, 0.984, 0.596}},
    {"palevioletred", {0.686, 0.933, 0.933}},
    {"papayawhip", {1, 0.937, 0.835}},
    {"peachpuff", {1, 0.855, 0.725}},
    {"peru", {0.804, 0.522, 0.247}},
    {"pink", {1, 0.753, 0.796}},
    {"plum", {0.867, 0.627, 0.867}},
    {"powderblue", {0.69, 0.878, 0.902}},
    {"purple", {0.502, 0, 0.502}},
    {"red", {1, 0, 0}},
    {"rosybrown", {0.737, 0.561, 0.561}},
    {"royalblue", {0.255, 0.412, 0.882}},
    {"saddlebrown", {0.545, 0.271, 0.0745}},
    {"salmon", {0.98, 0.502, 0.447}},
    {"sandybrown", {0.98, 0.643, 0.376}},
    {"seagreen", {0.18, 0.545, 0.341}},
    {"seashell", {1, 0.961, 0.933}},
    {"sienna", {0.627, 0.322, 0.176}},
    {"silver", {0.753, 0.753, 0.753}},
    {"skyblue", {0.529, 0.808, 0.922}},
    {"slateblue", {0.416, 0.353, 0.804}},
    {"slategray", {0.439, 0.502, 0.565}},
    {"slategrey", {0.439, 0.502, 0.565}},
    {"snow", {1, 0.98, 0.98}},
    {"springgreen", {0, 1, 0.498}},
    {"steelblue", {0.275, 0.51, 0.706}},
    {"tan", {0.824, 0.706, 0.549}},
    {"teal", {0, 0.502, 0.502}},
    {"thistle", {0.847, 0.749, 0.847}},
    {"tomato", {1, 0.388, 0.278}},
    {"turquoise", {0.251, 0.878, 0.816}},
    {"violet", {0.933, 0.51, 0.933}},
    {"wheat", {0.961, 0.871, 0.702}},
    {"white", {1, 1, 1}},
    {"whitesmoke", {0.961, 0.961, 0.961}},
    {"yellow", {1, 1, 0}},
    {"yellowgreen", {0.604, 0.804, 0.196}},
};

constexpr WhitePoint white_points[] = {
    {"A", "10", {1.111420406956693, 1, 0.3519978321919493}},
    {"A", "2", {1.098466069456375, 1, 0.3558228003436005}},
    {"A", "R", {1.098466069456375, 1, 0.3558228003436005}},
    {"B", "10", {0.9917777147717607, 1, 0.8434930535866175}},
    {"B", "2", {0.9909274480248003, 1, 0.8531327322886154}},
    {"B", "R", {0.9909274480248003, 1, 0.8531327322886154}},
    {"C", "10", {0.9728569189782166, 1, 1.1614480488951577}},
    {"C", "2", {0.980705971659919, 1, 1.1822494939271255}},
    {"C", "R", {0.980705971659919, 1, 1.1822494939271255}},
    {"D50", "10", {0.9672062750333777, 1, 0.8142801513128616}},
    {"D50", "2", {0.9642119944211994, 1, 0.8251882845188288}},
    {"D50", "R", {0.9639501491621826, 1, 0.8241280285499208}},
    {"D55", "10", {0.9579665682254781, 1, 0.9092525159847462}},
    {"D55", "2", {0.956797052643698, 1, 0.9214805860173273}},
    {"D55", "R", {0.9565317453467969, 1, 0.9202554587037198}},
    {"D65", "10", {0.94809667673716, 1, 1.0730513595166162}},
    {"D65", "2", {0.95047, 1.0, 1.08883}},
    {"D65", "R", {0.9532057125493769, 1, 1.0853843816469158}},
    {"D75", "10", {0.9441713925645873, 1, 1.2064272211720228}},
    {"D75", "2", {0.9497220898840717, 1, 1.226393520724154}},
    {"D75", "R", {0.9497220898840717, 1, 1.226393520724154}},
    {"E", "10", {1.0, 1.0, 1.0}},
    {"E", "2", {1.0, 1.0, 1.0}},
    {"E", "R", {1.0, 1.0, 1.0}},
};

constexpr StainMatrix stain_matrices[] = {
    {"hed_from_rgb", {1.8779827368521356, -1.0076786862855642, -0.5561158181996246, -0.06590806222356334, 1.1347303724996625, -0.13552179862837116, -0.6019073634392891, -0.4804141884970579, 1.5735880719641926}},
    {"rgb_from_hed", {0.65, 0.7, 0.29, 0.07, 0.99, 0.11, 0.27, 0.57, 0.78}},
    {"hdx_from_rgb", {1.2001370152970128, -0.6897672021124063, 1.05605386664475, 0.6852333815986897, 0.023609908678645788, -1.1785755564151525, -0.9178089531067686, 1.5095360337877535, 0.5009866377523758}},
    {"rgb_from_hdx", {0.65, 0.704, 0.286, 0.268, 0.57, 0.776, 0.38328400000000007, -0.4277520000000001, 0.181828}},
    {"fgx_from_rgb", {-0.422976939696932, 1.2478310283227245, 0.17179157394142303, 1.3145699209566477, -0.6807618165200487, 0.40618106935627823, 0.3410858967702799, -0.04595166812376393, -1.3524145864552817}},
    {"rgb_from_fgx", {0.46420921, 0.83008335, 0.30827187, 0.94705542, 0.25373821, 0.19650764, 0.08489736762464131, 0.200729888993671, -0.6683473216583429}},
    {"bex_from_rgb", {1.2723860408068295, -0.7005818617793117, -0.06873154668730173, -0.13335615302779313, 1.0381409945753772, -0.357545574527087, 0.03240122842657424, 0.26316373400303317, 1.2274892079190902}},
    {"rgb_from_bex", {0.834750233, 0.513556283, 0.196330403, 0.092789, 0.954111, 0.283111, -0.04192756430031999, -0.218109671450896, 0.7487920056145759}},
    {"rbd_from_rgb", {-1.329529765268373, 1.6220065562422237, 0.26012351277632695, 2.129702279687234, -0.15853909548376044, -1.2570762377221596, -1.105175673105411, -0.4437248358855317, 2.1221911779350195}},
    {"rgb_from_rbd", {0.21393921, 0.85112669, 0.47794022, 0.74890292, 0.60624161, 0.26731082, 0.268, 0.57, 0.776}},
    {"gdx_from_rgb", {1.0775669552047469, -0.21523400754329763, 0.045289536055350466, -0.13968984985707972, 0.6333097461309045, -0.9094296333490446, -0.26954217728909374, 0.8978043282564281, 0.652367648641909}},
    {"rgb_from_gdx", {0.98003, 0.144316, 0.133146, 0.268, 0.57, 0.776, 0.03609599600000002, -0.724820152, 0.519940412}},
    {"hax_from_rgb", {1.5136931727740504, -1.014402419002445, 1.0343837105723173, 0.4557872565435474, 0.29161645251755025, -1.3221981493155526, -1.065646122062203, 1.5876349292980207, 0.9037695288326664}},
    {"rgb_from_hax", {0.65, 0.704, 0.286, 0.2743, 0.6796, 0.6803, 0.28456560000000003, -0.3637452, 0.24863280000000004}},
    {"bro_from_rgb", {1.2267688900350686, -0.8483946711115434, 0.3013222107162683, -0.06556825726781024, 1.5361294773466845, -0.8084770509836517, -0.1164395180785728, -0.5128098451633083, 1.3693115875242827}},
    {"rgb_from_bro", {0.853033, 0.508733, 0.112656, 0.09289875, 0.8662008, 0.49098468, 0.10732849, 0.36765403, 0.9237484}},
    {"bpx_from_rgb", {1.1290162395802812, -0.5619910021247156, 0.48367952480604165, 0.24230695776056788, 0.5953170656142875, -0.797849286824797, -0.4364207960468451, 0.9239139445248491, 0.8082969647914633}},
    {"rgb_from_bpx", {0.7995107, 0.5913521, 0.10528667, 0.09997159, 0.73738605, 0.6680326, 0.3174055591695065, -0.5235735358431147, 0.530429627318896}},
    {"ahx_from_rgb", {1.7793644983916623, -1.0218302109280823, 0.19629008838878242, -0.9684035743867276, 1.6116973914616244, -1.024498976403701, -0.7141742990862209, 0.9858934763866756, 1.878253091838165}},
    {"rgb_from_ahx", {0.874622, 0.457711, 0.158256, 0.552556, 0.7544, 0.353744, 0.042524193584, -0.221946982432, 0.406903877484}},
    {"hpx_from_rgb", {1.796248629320238, -1.3532430626886411, -0.5396001977732555, -0.40217098263123624, 1.3146414393882129, -0.19159601757688152, 0.49097939203162966, -0.2632254972363925, 1.817187791288268}},
    {"rgb_from_hpx", {0.644211, 0.716556, 0.266844, 0.175411, 0.972178, 0.154589, -0.14864819074800004, -0.05278056139499999, 0.5005959570419999}},
};
PyObject* cached_numpy_module = nullptr;
nb::module_ numpy() {
    if (cached_numpy_module) return nb::borrow<nb::module_>(cached_numpy_module);
    return nb::module_::import_("numpy");
}

array checked(nb::handle obj) {
    auto a = as_array(obj);
    check_array_storage_with_buffers(a);
    return a;
}

array cast_array(const array& a, const dtype& dt, int flags = 0) {
    auto* result = PyArray_FromArray(a.array_ptr(), reinterpret_cast<PyArray_Descr*>(dt.inc_ref().ptr()),
                                     flags | NPY_ARRAY_FORCECAST | NPY_ARRAY_ENSUREARRAY);
    if (!result) throw nb::python_error();
    return nb::steal<array>(result);
}

constexpr int dense_flags = NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS;

array real_image(const array& a, bool dense = true) {
    auto dt = a.dtype();
    if (dt.num() == NPY_HALF) dt = dtype::of<float>();
    else {
        pixel_type(dt, false);
        if (!is_native_byteorder(dt)) dt = dtype::from_args(dt.attr("type"));
    }
    return cast_array(a, dt, dense ? dense_flags : 0);
}

dtype float_dtype(const array& a) {
    return a.dtype().num() == NPY_FLOAT ? dtype::of<float>() : dtype::of<double>();
}

std::vector<Py_ssize_t> dimensions(const array& a) {
    return {a.shape(), a.shape()+a.ndim()};
}

Py_ssize_t axis_argument(nb::handle axis) {
    if (axis.is_none()) return -1;
    auto index = nb::borrow<nb::object>(axis);
    if (PyTuple_Check(axis.ptr()) || PyList_Check(axis.ptr())) {
        auto seq = nb::tuple(index);
        if (seq.size() != 1) throw nb::value_error("only a single channel axis is currently supported");
        index = seq[0];
    }
    auto i = PyNumber_AsSsize_t(index.ptr(), PyExc_OverflowError);
    if (PyErr_Occurred()) throw nb::python_error();
    return i;
}

array move_axis(const array& a, Py_ssize_t from, Py_ssize_t to) {
    const auto nd = a.ndim();
    const auto f = from < 0 ? from + nd : from;
    const auto t = to < 0 ? to + nd : to;
    if (f == t && f >= 0 && f < nd) return a;
    return nb::cast<array>(numpy().attr("moveaxis")(a, from, to));
}

array channels_last(nb::handle image, Py_ssize_t axis, int channels = 3, bool extra = false) {
    auto a = move_axis(checked(image), axis, -1);
    if (a.ndim() == 0 || (extra ? a.shape(a.ndim()-1) < channels : a.shape(a.ndim()-1) != channels))
        throw nb::value_error(("the input array must have " + std::string(extra ? "at least " : "") +
                               std::to_string(channels) + " channels").c_str());
    return a;
}

void warn(const std::string& message) {
    if (PyErr_WarnEx(PyExc_UserWarning, message.c_str(), 1) < 0) throw nb::python_error();
}

double real_scalar(nb::handle value, const char* name) {
    double result;
    if (!nb::try_cast(value, result))
        throw nb::type_error((std::string(name) + " must be a real scalar").c_str());
    return result;
}

array normalized(const array& image) {
    if (image.dtype().kind() == 'f') return image;
    auto output = empty_c_array(dtype::of<double>(), image.shape(), int(image.ndim()));
    auto type = pixel_type(image.dtype());
    {
        nb::gil_scoped_release release;
        convert_into(image.data(), output.mutable_data(), image.size(), type, PixelType::float64);
    }
    return output;
}

array transform(nb::handle input, Py_ssize_t axis, ColorTransform op) {
    auto a = real_image(channels_last(input, axis));
    auto type = pixel_type(a.dtype());
    if (op == ColorTransform::ycbcr2rgb && (type == PixelType::boolean || type == PixelType::int8))
        throw nb::value_error("YCbCr offsets are not representable in this dtype");
    auto out = empty_c_array(float_dtype(a), a.shape(), int(a.ndim()));
    {
        nb::gil_scoped_release release;
        color_transform_into(a.data(), out.mutable_data(), a.size()/3, type, op);
    }
    return move_axis(out, -1, axis);
}

nb::object grayscale(nb::object input, nb::object channel) {
    auto a = real_image(channels_last(input, axis_argument(channel)));
    auto shape = dimensions(a);
    shape.pop_back();
    if (a.dtype().kind() != 'f' && a.dtype().num() != NPY_UINT8) a = normalized(a);
    auto output = empty_c_array(float_dtype(a), shape.data(), int(shape.size()));
    auto type = pixel_type(a.dtype());
    {
        nb::gil_scoped_release release;
        const auto n = size_t(output.size());
        if (type == PixelType::uint8)
            rgb2gray_into(static_cast<const uint8_t*>(a.data()), static_cast<double*>(output.mutable_data()), 1, n);
        else if (type == PixelType::float32)
            rgb2gray_into(static_cast<const float*>(a.data()), static_cast<float*>(output.mutable_data()), 1, n);
        else rgb2gray_into(static_cast<const double*>(a.data()), static_cast<double*>(output.mutable_data()), 1, n);
    }
    if (shape.empty()) return output[nb::tuple()];
    return output;
}

array expand(nb::handle image, nb::object alpha, int channels, Py_ssize_t axis) {
    auto a = checked(image);
    auto dt = a.dtype();
    if (has_object(dt)) throw nb::type_error("grayscale expansion requires fixed-size values");
    const bool native = is_native_byteorder(dt);
    if (!native) {
        dt = dtype::from_args(numpy().attr("result_type")(dt, dt));
        if (has_object(dt)) throw nb::type_error("grayscale expansion requires fixed-size values");
        a = cast_array(a, dt, dense_flags);
    } else if (channels == 4 && !is_c_contiguous(a)) {
        a = cast_array(a, dt, dense_flags);
    }
    nb::object opacity = nb::none();
    array opa;
    if (channels == 4) {
        auto np = numpy();
        if (alpha.is_none()) {
            const char kind = dt.kind();
            if (kind == 'b' || kind == 'f') alpha = nb::int_(1);
            else if (kind == 'u' || kind == 'i') alpha = np.attr("iinfo")(dt).attr("max");
            else throw nb::type_error("provide alpha for this image dtype");
        }
        auto raw = checked(alpha);
        auto converted = cast_array(raw, dt);
        if (!nb::cast<bool>(np.attr("array_equal")(converted, raw)))
            warn("alpha cannot be safely cast to image dtype " + nb::cast<std::string>(dt.attr("name")));
        try { opacity = np.attr("broadcast_to")(converted, a.attr("shape")); }
        catch (nb::python_error& e) {
            if (e.matches(PyExc_ValueError)) throw nb::value_error("alpha.shape must match image.shape");
            throw;
        }
        opa = cast_array(nb::cast<array>(opacity), dt, dense_flags);
    }
    auto shape = dimensions(a); shape.push_back(channels);
    auto output = empty_c_array(dt, shape.data(), int(shape.size()));
    const auto bytes = dt.itemsize();
    if (a.size() && bytes) {
        const void* alpha_data = channels == 4 ? opa.data() : nullptr;
        if (channels == 4 || is_c_contiguous(a)) {
            std::ptrdiff_t offset = 0;
            nb::gil_scoped_release release;
            gray_expand_rows_into(a.data(), alpha_data, output.mutable_data(), 1, a.size(), bytes,
                                  channels, &offset, &offset, bytes, bytes);
        } else if (a.ndim() <= 1) {
            std::ptrdiff_t offset = 0;
            const std::ptrdiff_t step = a.ndim() == 1 ? a.strides(0) : bytes;
            nb::gil_scoped_release release;
            gray_expand_rows_into(a.data(), nullptr, output.mutable_data(), 1, a.size(), bytes,
                                  3, &offset, &offset, step, step);
        } else {
            const auto nd = a.ndim();
            const std::size_t cols = std::size_t(a.shape(nd - 1));
            const std::size_t rows = std::size_t(a.size()) / cols;
            const std::ptrdiff_t step = a.strides(nd - 1);
            std::vector<std::ptrdiff_t> offsets(rows);
            if (nd == 2) {
                const std::ptrdiff_t row_stride = a.strides(0);
                for (std::size_t r = 0; r < rows; ++r) offsets[r] = std::ptrdiff_t(r) * row_stride;
            } else {
                std::vector<Py_ssize_t> coords(std::size_t(nd - 1), 0);
                std::ptrdiff_t cur = 0;
                for (std::size_t r = 0; r < rows; ++r) {
                    offsets[r] = cur;
                    for (Py_ssize_t d = nd - 2; d >= 0; --d) {
                        if (++coords[std::size_t(d)] < a.shape(d)) {
                            cur += a.strides(d);
                            break;
                        }
                        coords[std::size_t(d)] = 0;
                        cur -= (a.shape(d) - 1) * a.strides(d);
                    }
                }
            }
            nb::gil_scoped_release release;
            gray_expand_rows_into(a.data(), nullptr, output.mutable_data(), rows, cols, bytes,
                                  3, offsets.data(), offsets.data(), step, step);
        }
    }
    return move_axis(output, -1, axis);
}

array composite(nb::object input, nb::object background, nb::object channel) {
    if (!PyLong_Check(channel.ptr())) throw nb::type_error("channel_axis must be an integer");
    auto axis = axis_argument(channel);
    auto a = real_image(channels_last(input, axis, 4));
    auto bg = as_c_array<double>(checked(background));
    if (bg.size() != 3) throw nb::value_error("background must contain 3 RGB values");
    Triple values;
    for (int i = 0; i < 3; ++i) {
        values[i] = bg.data()[i];
        if (values[i] < 0 || values[i] > 1) throw nb::value_error("background RGB values must be floats between 0 and 1.");
    }
    auto shape = dimensions(a); shape.back() = 3;
    auto output = empty_c_array(float_dtype(a), shape.data(), int(shape.size()));
    auto type = pixel_type(a.dtype());
    std::ptrdiff_t offset = 0;
    auto stride = a.itemsize();
    {
        nb::gil_scoped_release release;
        rgba2rgb_rows_into(a.data(), output.mutable_data(), 1, a.size()/4, type, values.data(), &offset, 4*stride, stride);
    }
    return move_axis(output, -1, axis);
}

bool ci_equal_upper(std::string_view input, const char* upper) {
    std::size_t k = 0;
    for (; k < input.size() && upper[k] != '\0'; ++k) {
        char c = input[k];
        if (c >= 'a' && c <= 'z') c = char(c - ('a' - 'A'));
        if (c != upper[k]) return false;
    }
    return k == input.size() && upper[k] == '\0';
}

Triple whitepoint(std::string_view illuminant, std::string_view observer) {
    for (const auto& w : white_points)
        if (ci_equal_upper(illuminant, w.illuminant) && ci_equal_upper(observer, w.observer)) return w.xyz;
    auto uppercase = [](std::string_view sv) {
        std::string s(sv);
        for (char& c : s) if (c >= 'a' && c <= 'z') c = char(c - ('a' - 'A'));
        return s;
    };
    throw nb::value_error(("Unknown illuminant/observer combination (" + uppercase(illuminant) + ", " +
                           uppercase(observer) + ")").c_str());
}

template<class T>
void exceptional_hsv(const T* source, T* dest, size_t n, PerceptualTransform op) {
    for (size_t i = 0; i < n; ++i, source += 3, dest += 3) {
        T a = source[0], b = source[1], c = source[2];
        if (op == PerceptualTransform::rgb2hsv) {
            if (std::isnan(a) || std::isnan(b) || std::isnan(c)) {
                std::fill_n(dest, 3, T(0)); continue;
            }
            T v = std::max({a,b,c}), d = v-std::min({a,b,c});
            T h = c == v ? 4+(a-b)/d : (b == v ? 2+(c-a)/d : (b-c)/d);
            h = std::fmod(h/T(6), T(1));
            T s = d == 0 ? T(0) : d/v;
            dest[0] = d == 0 || std::isnan(h) ? T(0) : (h < 0 ? h+1 : h);
            dest[1] = std::isnan(s) ? T(0) : s;
            dest[2] = v;
        } else {
            T sector = std::floor(a*T(6)), f = a*T(6)-sector;
            T p = c*(1-b), q = c*(1-f*b), t = c*(1-(1-f)*b);
            std::array<std::array<T,3>,6> rgb{{{c,t,p},{q,c,p},{p,c,t},{p,q,c},{t,p,c},{c,p,q}}};
            // The reference converts sectors to uint8 before taking modulo six.
            auto k = std::isfinite(sector) ? int(std::fmod(sector, T(256))) : 0;
            auto value = rgb[static_cast<uint8_t>(k)%6];
            std::copy(value.begin(), value.end(), dest);
        }
    }
}

array perceptual(nb::handle input, Py_ssize_t axis, PerceptualTransform op, const Triple& w) {
    using P = PerceptualTransform;
    auto a = real_image(channels_last(input, axis, 3, op == P::lab2lch || op == P::lch2lab));
    const auto channels = a.shape(a.ndim()-1), n = a.size()/channels;
    const auto type = pixel_type(a.dtype());
    auto dt = float_dtype(a);
    auto out = empty_c_array(dt, a.shape(), int(a.ndim()));
    std::optional<std::array<double, 2>> uv;
    if (op == P::xyz2luv || op == P::luv2xyz || op == P::rgb2luv || op == P::luv2rgb) {
        auto np = numpy();
        auto white = np.attr("asarray")(nb::cast(w), dt);
        auto factors = np.attr("asarray")(nb::make_tuple(1,15,3), dt);
        auto denom = np.attr("dot")(factors, white);
        uv = {nb::cast<double>(nb::int_(4)*white[nb::int_(0)]/denom),
              nb::cast<double>(nb::int_(9)*white[nb::int_(1)]/denom)};
    }
    PerceptualInfo info;
    {
        nb::gil_scoped_release release;
        info = perceptual_into(a.data(), out.mutable_data(), n, type, op, w, channels, channels, 1, uv);
    }
    if (info.unsupported) {
        auto raw = normalized(a);
        if (type == PixelType::float32)
            exceptional_hsv(static_cast<const float*>(raw.data()), static_cast<float*>(out.mutable_data()), n, op);
        else exceptional_hsv(static_cast<const double*>(raw.data()), static_cast<double*>(out.mutable_data()), n, op);
    }
    if (info.negative_z) {
        if (a.ndim() == 1 && type == PixelType::float32) {
            auto one = alloc_c_array<double>({3});
            lab_scalar_negative_z_into(static_cast<const float*>(a.data()), one.mutable_data(), op, w);
            out = std::move(one);
        }
        std::string route = op == P::lab2xyz ? " to XYZ" : ", via XYZ to sRGB";
        warn("Conversion from CIE-LAB" + route + " color space resulted in " +
             std::to_string(info.negative_z) + " negative Z values that have been clipped to zero");
    }
    return move_axis(out, -1, axis);
}

array stain(nb::handle input, nb::handle matrix, Py_ssize_t axis, bool combine) {
    auto a = real_image(channels_last(input, axis));
    auto mat = real_image(checked(matrix), false);
    if (mat.ndim() < 2 || mat.shape(mat.ndim()-2) != 3)
        throw nb::value_error("stain matrix must have three rows");
    constexpr double adjustment = 13.815510557964274;
    auto np = numpy();
    auto work = dtype::from_args(np.attr("result_type")(float_dtype(a), np.attr("float64")(adjustment)));
    auto dt = dtype::from_args(np.attr("result_type")(work, mat.dtype()));
    if (mat.ndim() > 2) {
        // Generalized matrix multiplication also accepts a batch of transforms.
        nb::object values = normalized(a);
        nb::object result;
        if (combine) {
            result = np.attr("matmul")(values * np.attr("float64")(-adjustment), mat);
            result = np.attr("clip")(np.attr("exp")(result), 0, 1);
        } else {
            auto logs = np.attr("log")(np.attr("maximum")(values, 1.e-6));
            result = np.attr("maximum")(np.attr("matmul")(logs / np.attr("float64")(-adjustment), mat), 0);
        }
        return move_axis(nb::cast<array>(result), -1, axis);
    }
    auto weights = as_c_array<double>(mat.attr("T"));
    auto shape = dimensions(a); shape.back() = mat.shape(1);
    auto out = empty_c_array(dt, shape.data(), int(shape.size()));
    auto src = pixel_type(a.dtype()), dest = pixel_type(dt), intermediate = pixel_type(work);
    {
        nb::gil_scoped_release release;
        stain_transform_into(a.data(), out.mutable_data(), a.size()/3, src,
                             combine ? StainTransform::combine : StainTransform::separate,
                             weights.data(), shape.back(), intermediate, dest, 3, 1, adjustment);
    }
    return move_axis(out, -1, axis);
}

struct Distances {
    nb::object euclidean, weighted;
    bool legacy, svml;

    nb::object operator()(int op, nb::handle left, nb::handle right, Py_ssize_t axis,
                          std::array<nb::object,5> parameters) const {
        auto a = checked(left), b = checked(right);
        if (op == 1) {
            if (!a.ndim()) throw nb::value_error("expected a Lab channel axis");
            axis = (axis%a.ndim()+a.ndim())%a.ndim();
        }
        bool first_scalar = a.ndim() == 1, scalar = first_scalar && b.ndim() == 1;
        auto triple = [&](const array& x) {
            auto moved = real_image(channels_last(x, axis, 3, true), false);
            if (moved.shape(moved.ndim()-1) == 3) return moved;
            return nb::cast<array>(moved[nb::make_tuple(nb::ellipsis(), nb::slice(nb::none(), nb::int_(3), nb::none()))]);
        };
        auto np = numpy();
        auto pair = np.attr("broadcast_arrays")(triple(a), triple(b));
        a = nb::cast<array>(pair[nb::int_(0)]); b = nb::cast<array>(pair[nb::int_(1)]);
        const bool single = a.dtype().num() == NPY_FLOAT && b.dtype().num() == NPY_FLOAT;
        nb::object result;
        if (op == -1) result = euclidean(a, b, legacy && single && scalar);
        else {
            std::array<double,5> p;
            bool scalar_weights = true;
            for (size_t i = 0; i < p.size(); ++i) {
                if (PyArray_Check(parameters[i].ptr()) && checked(parameters[i]).ndim() > 0) scalar_weights = false;
                else p[i] = real_scalar(parameters[i], "distance weight");
            }
            if (scalar_weights) {
                auto single_type = dtype::of<float>().attr("type");
                unsigned mask = unsigned(Py_TYPE(parameters[3].ptr()) == reinterpret_cast<PyTypeObject*>(single_type.ptr())) |
                               (unsigned(Py_TYPE(parameters[4].ptr()) == reinterpret_cast<PyTypeObject*>(single_type.ptr())) << 1);
                result = weighted(a, b, op, p, !legacy || (op == 2 && first_scalar), single && scalar && op == 2,
                                  legacy && single && scalar && op == 0, mask, legacy && single && op == 1,
                                  svml && op == 1, op == 1);
            } else {
                // Broadcast spatial weights alongside the Lab components. Each
                // pixel then runs the same scalar SDK formula with its weights.
                auto shape = dimensions(a); shape.pop_back();
                nb::list args;
                args.append(np.attr("empty")(nb::cast(shape), "dtype"_a="V0"));
                for (const auto& param : parameters) args.append(param);
                auto weights = np.attr("broadcast_arrays")(*nb::tuple(args));
                shape = dimensions(nb::cast<array>(weights[nb::int_(0)]));
                auto image_shape = shape; image_shape.push_back(3);
                a = real_image(nb::cast<array>(np.attr("broadcast_to")(a, nb::cast(image_shape))));
                b = real_image(nb::cast<array>(np.attr("broadcast_to")(b, nb::cast(image_shape))));
                std::array<array_t<double, array::c_style>,5> w;
                for (int j = 0; j < 5; ++j) w[j] = as_c_array<double>(weights[nb::int_(j+1)]);
                auto out = empty_c_array(single ? dtype::of<float>() : dtype::of<double>(), shape.data(), int(shape.size()));
                auto at = pixel_type(a.dtype()), bt = pixel_type(b.dtype());
                auto ap = static_cast<const char*>(a.data()), bp = static_cast<const char*>(b.data());
                auto dest = static_cast<char*>(out.mutable_data());
                for (Py_ssize_t i = 0; i < out.size(); ++i) {
                    DistanceParameters ps{w[0].data()[i], w[1].data()[i], w[2].data()[i], w[3].data()[i], w[4].data()[i]};
                    delta_e_into(ap+i*3*a.itemsize(), bp+i*3*b.itemsize(), dest+i*out.itemsize(), 1,
                                 at, bt, static_cast<DistanceMetric>(op), ps, !legacy);
                }
                result = out;
            }
        }
        if (nb::cast<array>(result).ndim() == 0) return result[nb::tuple()];
        return result;
    }
};

Py_ssize_t distance_axis(nb::handle axis) {
    if (axis.is_none()) throw nb::type_error("Lab distances require a channel axis");
    return axis_argument(axis);
}

array label_rgb(nb::handle labels, nb::object image, nb::object colors, nb::object alpha, nb::object bg_label,
                nb::object bg_color, nb::object image_alpha, const std::string& kind,
                nb::object saturation, Py_ssize_t axis, const nb::dict& color_dict) {
    const bool overlay = kind == "overlay";
    if (!overlay && kind != "avg") throw nb::value_error("`kind` must be either 'overlay' or 'avg'.");
    auto lab = real_image(checked(labels));
    if (overlay && !lab.size()) throw nb::value_error("zero-size array to reduction operation minimum which has no identity");
    auto np = numpy();
    auto bg_index = nb::steal<nb::object>(PyNumber_Index(bg_label.ptr()));
    if (!bg_index.is_valid()) throw nb::python_error();
    if (overlay && lab.dtype().kind() == 'u' && bg_index < nb::int_(0))
        throw nb::value_error("negative background label is outside the unsigned label dtype");
    if (lab.size() && (overlay || bg_index < nb::int_(0))) {
        auto low = lab.attr("min")();
        if (!std::isfinite(nb::cast<double>(low))) throw nb::value_error("labels must be finite");
        nb::object offset = low < bg_index ? low : bg_index;
        if (offset < nb::int_(0) || (lab.dtype().kind() == 'f' && !offset.equal(nb::int_(0)))) {
            if (lab.dtype().kind() == 'b') lab = cast_array(lab, dtype::of<int64_t>(), dense_flags);
            lab = real_image(nb::cast<array>(lab - offset));
            bg_index = nb::int_(bg_index - offset);
        }
    }
    uint64_t background;
    if (!nb::try_cast(bg_index, background)) throw nb::value_error("background label exceeds the supported integer range");
    std::vector<uint64_t> ranks(lab.size());
    LabelSummary info;
    auto type = pixel_type(lab.dtype());
    if (!label_ranks(lab.data(), ranks.size(), type, false, background, overlay, ranks.data(), info))
        throw nb::value_error("labels must be finite and representable as region indices");
    const bool has_image = !image.is_none();
    array src;
    dtype source_dtype;
    bool rgb = false;
    if (has_image) {
        auto moved = move_axis(checked(image), axis, -1);
        source_dtype = moved.dtype();
        src = real_image(moved);
        rgb = src.ndim() == lab.ndim()+1;
        if ((!rgb && src.ndim() != lab.ndim()) || !std::equal(lab.shape(), lab.shape()+lab.ndim(), src.shape()))
            throw nb::value_error("`image` and `label` must be the same shape");
        if (rgb && src.shape(lab.ndim()) != 3) throw nb::value_error("`image` must be RGB (image.shape[-1] must be 3).");
    }
    auto shape = dimensions(lab); shape.push_back(3);
    if (!overlay) {
        if (!has_image || lab.ndim() == 0) throw nb::value_error("average colors require an image and a label field");
        if (source_dtype.num() != NPY_UINT8 && source_dtype.kind() != 'f')
            src = cast_array(src, dtype::of<double>(), dense_flags);
        auto dt = src.dtype();
        auto bg = empty_c_array(dt, std::array<Py_ssize_t,1>{3}.data(), 1);
        if (info.has_background) bg[nb::ellipsis()] = bg_color;
        auto out = empty_c_array(dt, shape.data(), int(shape.size()));
        label_average(ranks.data(), ranks.size(), info.regions, src.data(), pixel_type(dt), rgb,
                      bg.data(), info.has_background, out.mutable_data());
        return move_axis(cast_array(out, source_dtype), -1, axis);
    }
    double sat = real_scalar(saturation, "saturation");
    if (!(sat >= 0 && sat <= 1)) warn("saturation must be in range [0, 1]");
    if (has_image) {
        if (src.size() && nb::cast<double>(src.attr("min")()) < 0) warn("Negative intensities in `image` are not supported");
        if (src.dtype().num() != NPY_UINT8 && src.dtype().kind() != 'f') src = normalized(src);
        if (rgb) {
            auto hsv = perceptual(src, -1, PerceptualTransform::rgb2hsv, {1,1,1});
            label_saturation(hsv.mutable_data(), ranks.size(), pixel_type(hsv.dtype()), sat);
            src = perceptual(hsv, -1, PerceptualTransform::hsv2rgb, {1,1,1});
        }
    }
    auto vector = [&](nb::object color) {
        if (PyUnicode_Check(color.ptr())) {
            if (!color_dict.contains(color)) throw nb::value_error("unknown RGB color name");
            color = color_dict[color];
        }
        auto values = color[nb::slice(nb::none(), nb::int_(3), nb::none())];
        auto v = checked(values);
        if (v.ndim() != 1 || v.size() != 3) throw nb::value_error("a color must have three components");
        return v;
    };
    if (colors.is_none()) colors = nb::make_tuple("red","blue","yellow","magenta","green","indigo","darkorange","cyan","pink","yellowgreen");
    nb::list palette;
    palette.append(vector(bg_color.is_none() ? nb::make_tuple(0,0,0) : bg_color));
    auto entries = nb::tuple(colors);
    if (!entries.size()) throw nb::value_error("colors must contain at least one color");
    for (size_t i = 0; i < std::min(entries.size(), info.regions-1); ++i) palette.append(vector(entries[i]));
    if (palette.size() == 1) palette.append(palette[0]);
    if (!has_image) alpha = nb::int_(1);
    auto scaled = nb::cast<array>(np.attr("stack")(palette) * alpha);
    auto weights = as_c_array<double>(scaled);
    auto image_dt = has_image ? float_dtype(src) : dtype::of<double>();
    auto dt = dtype::from_args(np.attr("result_type")(scaled.dtype(), image_dt));
    auto out = empty_c_array(dt, shape.data(), int(shape.size()));
    double opacity = has_image ? real_scalar(image_alpha, "image_alpha") : 1.;
    label_overlay(ranks.data(), ranks.size(), has_image ? src.data() : nullptr,
                  has_image ? pixel_type(src.dtype()) : PixelType::float64, rgb, weights.data(), palette.size(),
                  opacity, 1-opacity, has_image ? 1-real_scalar(alpha, "alpha") : 0.,
                  bg_color.is_none() && info.has_background, info.background, out.mutable_data(), dt.num()==NPY_FLOAT);
    return move_axis(out, -1, axis);
}

constexpr const char* linear_names[] = {"rgb2yuv","yuv2rgb","rgb2yiq","yiq2rgb","rgb2ypbpr","ypbpr2rgb",
    "rgb2ycbcr","ycbcr2rgb","rgb2ydbdr","ydbdr2rgb","rgb2rgbcie","rgbcie2rgb","rgb2xyz","xyz2rgb"};
constexpr const char* perceptual_names[] = {"rgb2hsv","hsv2rgb","xyz2lab","lab2xyz","rgb2lab","lab2rgb",
    "lab2lch","lch2lab","xyz2luv","luv2xyz","rgb2luv","luv2rgb"};

nb::object colorspace(nb::object value, const std::string& from, const std::string& to, nb::object channel) {
    auto lookup = [](std::string name) {
        for (char& c : name) if (c >= 'A' && c <= 'Z') c += 'a'-'A';
        constexpr std::string_view spaces[]{"yuv","yiq","ypbpr","ycbcr","ydbdr","rgb cie","xyz","hsv","rgb"};
        auto it = std::find(std::begin(spaces), std::end(spaces), name);
        if (it == std::end(spaces)) throw nb::value_error(("unknown color space " + name).c_str());
        return int(it-std::begin(spaces));
    };
    int left = lookup(from), right = lookup(to);
    if (left == 8 && right == 8) return value;
    auto axis = axis_argument(channel);
    if (left == 7) value = perceptual(value, axis, PerceptualTransform::hsv2rgb, {1,1,1});
    else if (left < 7) value = transform(value, axis, static_cast<ColorTransform>(2*left+1));
    if (right == 7) return perceptual(value, axis, PerceptualTransform::rgb2hsv, {1,1,1});
    if (right < 7) return transform(value, axis, static_cast<ColorTransform>(2*right));
    return value;
}
} // namespace

void bind_api_color(nb::module_& m) {
    auto sub = m.def_submodule("color");
    sub.attr("__file__") = nb::none();
    nb::list names;
    auto rgb_colors = sub.def_submodule("rgb_colors");
    rgb_colors.attr("__file__") = nb::none();
    nb::dict palette;
    for (auto& c : named_colors) {
        nb::list components;
        for (double x : c.rgb) {
            if (x == 0 || x == 1) components.append(int(x));
            else components.append(x);
        }
        auto rgb = nb::tuple(components);
        rgb_colors.attr(c.name) = rgb;
        palette[c.name] = rgb;
    }
    sub.attr("color_dict") = palette;
    sub.attr("rgb_dict") = palette;
    nb::module_::import_("sys").attr("modules")["slimcv.color.rgb_colors"] = rgb_colors;
    sub.def("label2rgb", [palette](nb::object label, nb::object image, nb::object colors, nb::object alpha,
            nb::object bg_label, nb::object bg_color, nb::object image_alpha, const std::string& kind,
            nb::object saturation, nb::object channel) {
        return label_rgb(label, image, colors, alpha, bg_label, bg_color, image_alpha, kind, saturation, axis_argument(channel), palette);
    }, "label"_a, "image"_a=nb::none(), "colors"_a=nb::none(), "alpha"_a.none()=.3, "bg_label"_a=0,
       "bg_color"_a.none()=nb::make_tuple(0,0,0), "image_alpha"_a.none()=1, "kind"_a="overlay",
       nb::kw_only(), "saturation"_a=0, "channel_axis"_a=-1);
    sub.def("rgb2gray", &grayscale, "rgb"_a, nb::kw_only(), "channel_axis"_a.none()=-1);
    sub.def("gray2rgb", [](nb::object a, nb::object axis){return expand(a, nb::none(), 3, axis_argument(axis));},
            "image"_a, nb::kw_only(), "channel_axis"_a=-1);
    sub.def("gray2rgba", [](nb::object a, nb::object alpha, nb::object axis){return expand(a, alpha, 4, axis_argument(axis));},
            "image"_a, "alpha"_a=nb::none(), nb::kw_only(), "channel_axis"_a=-1);
    sub.def("rgba2rgb", &composite, "rgba"_a, "background"_a=nb::make_tuple(1,1,1), nb::kw_only(), "channel_axis"_a=-1);
    for (const char* name : {"label2rgb","rgb2gray","gray2rgb","gray2rgba","rgba2rgb"}) names.append(name);

    for (int i = 0; i < int(std::size(linear_names)); ++i) {
        auto name = std::string(linear_names[i]);
        auto lhs = name.substr(0, name.find('2')), rhs = name.substr(name.find('2')+1);
        auto op = static_cast<slimcv::ColorTransform>(i);
        sub.def(linear_names[i], [op](nb::object a, nb::object axis){return transform(a, axis_argument(axis), op);},
                nb::arg(lhs.c_str()), nb::kw_only(), "channel_axis"_a.none()=-1);
        names.append(linear_names[i]);
        auto mat = alloc_c_array<double>({3,3});
        const auto& coefficients = slimcv::detail::color_spec(op).matrix;
        std::copy(coefficients.begin(), coefficients.end(), mat.mutable_data());
        sub.attr((rhs+"_from_"+lhs).c_str()) = mat;
    }
    for (int i = 0; i < int(std::size(perceptual_names)); ++i) {
        auto name = std::string(perceptual_names[i]);
        auto arg = name.substr(0, name.find('2'));
        auto op = static_cast<slimcv::PerceptualTransform>(i);
        if ((i >= 2 && i <= 5) || i == 8 || i == 9) {
            sub.def(perceptual_names[i], [op](nb::object a, const std::string& illuminant, const std::string& observer,
                                              nb::object axis){return perceptual(a, axis_argument(axis), op, whitepoint(illuminant, observer));},
                    nb::arg(arg.c_str()), "illuminant"_a="D65", "observer"_a="2", nb::kw_only(), "channel_axis"_a.none()=-1);
        } else {
            sub.def(perceptual_names[i], [op](nb::object a, nb::object axis){return perceptual(a, axis_argument(axis), op, {0.95047,1,1.08883});},
                    nb::arg(arg.c_str()), nb::kw_only(), "channel_axis"_a.none()=-1);
        }
        names.append(perceptual_names[i]);
    }
    sub.def("xyz_tristimulus_values", [](nb::str illuminant, nb::str observer, nb::handle dt) -> nb::object {
        auto to_sv = [](const nb::str& s) -> std::string_view {
            Py_ssize_t len = 0;
            const char* ptr = PyUnicode_AsUTF8AndSize(s.ptr(), &len);
            if (!ptr) throw nb::python_error();
            return {ptr, std::size_t(len)};
        };
        const auto xyz = whitepoint(to_sv(illuminant), to_sv(observer));
        npy_intp dims[1] = {3};
        if (dt.ptr() == reinterpret_cast<PyObject*>(&PyFloat_Type)) {
            PyObject* out = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
            if (!out) throw nb::python_error();
            std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out)), xyz.data(), 3 * sizeof(double));
            return nb::steal<nb::object>(out);
        }
        PyArray_Descr* descr = nullptr;
        if (PyArray_DescrConverter(dt.ptr(), &descr) == NPY_SUCCEED && descr) {
            const int tnum = numpy_detail::descr_typenum(descr);
            const bool native_ord = is_native_byteorder(numpy_detail::descr_byteorder(descr));
            Py_DECREF(descr);
            if (native_ord && tnum == NPY_DOUBLE) {
                PyObject* out = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
                if (!out) throw nb::python_error();
                std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out)), xyz.data(), 3 * sizeof(double));
                return nb::steal<nb::object>(out);
            }
            if (native_ord && tnum == NPY_FLOAT) {
                PyObject* out = PyArray_SimpleNew(1, dims, NPY_FLOAT);
                if (!out) throw nb::python_error();
                auto* p = static_cast<float*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out)));
                p[0] = float(xyz[0]); p[1] = float(xyz[1]); p[2] = float(xyz[2]);
                return nb::steal<nb::object>(out);
            }
        } else {
            PyErr_Clear();
        }
        return numpy().attr("array")(nb::cast(xyz), dt);
    }, nb::kw_only(), "illuminant"_a, "observer"_a, "dtype"_a=nb::borrow<nb::object>((PyObject*)&PyFloat_Type));
    for (auto& entry : stain_matrices) {
        auto mat = alloc_c_array<double>({3,3});
        std::copy(entry.values.begin(), entry.values.end(), mat.mutable_data());
        sub.attr(entry.name) = mat;
    }
    for (bool combine : {false, true}) {
        sub.def(combine ? "combine_stains" : "separate_stains", [combine](nb::object a, nb::object mat, nb::object axis) {
            return stain(a, mat, axis_argument(axis), combine);
        }, nb::arg(combine ? "stains" : "rgb"), "conv_matrix"_a, nb::kw_only(), "channel_axis"_a.none()=-1);
        nb::object matrix = sub.attr(combine ? "rgb_from_hed" : "hed_from_rgb");
        sub.def(combine ? "hed2rgb" : "rgb2hed", [matrix, combine](nb::object a, nb::object axis) {
            return stain(a, matrix, axis_argument(axis), combine);
        }, nb::arg(combine ? "hed" : "rgb"), nb::kw_only(), "channel_axis"_a.none()=-1);
    }
    sub.def("convert_colorspace", &colorspace, "arr"_a, "fromspace"_a, "tospace"_a, nb::kw_only(), "channel_axis"_a.none()=-1);
    auto np = nb::module_::import_("numpy");
    if (!cached_numpy_module) {
        cached_numpy_module = np.ptr();
        Py_AtExit([]() noexcept { cached_numpy_module = nullptr; });
    }
    auto angle = np.attr("arctan2")(np.attr("full")(8, 0x1.3eb851eb851ecp+1), np.attr("full")(8, -0x1.892cd53d31f11p-10));
    Distances distance{m.attr("delta_e76"), m.attr("distance_metric"),
                       np.attr("lib").attr("NumpyVersion")(np.attr("__version__")) < nb::str("2.0.0"),
                       nb::cast<double>(angle[nb::int_(0)]) == 0x1.92472ef8b710dp+0};
    sub.def("deltaE_cie76", [distance](nb::object a, nb::object b, nb::object axis) {
        return distance(-1, a, b, distance_axis(axis), {});
    }, "lab1"_a, "lab2"_a, "channel_axis"_a=-1);
    sub.def("deltaE_ciede94", [distance](nb::object a, nb::object b, nb::object h, nb::object c, nb::object l,
                                         nb::object k1, nb::object k2, nb::object axis) {
        return distance(0, a, b, distance_axis(axis), {l,c,h,k1,k2});
    }, "lab1"_a, "lab2"_a, "kH"_a=1, "kC"_a=1, "kL"_a=1, "k1"_a=.045, "k2"_a=.015, nb::kw_only(), "channel_axis"_a=-1);
    sub.def("deltaE_ciede2000", [distance](nb::object a, nb::object b, nb::object l, nb::object c, nb::object h, Py_ssize_t axis) {
        return distance(1, a, b, axis, {l,c,h,nb::float_(.045),nb::float_(.015)});
    }, "lab1"_a, "lab2"_a, "kL"_a=1, "kC"_a=1, "kH"_a=1, nb::kw_only(), "channel_axis"_a=-1);
    sub.def("deltaE_cmc", [distance](nb::object a, nb::object b, nb::object l, nb::object c, nb::object axis) {
        return distance(2, a, b, distance_axis(axis), {l,c,nb::int_(1),nb::float_(.045),nb::float_(.015)});
    }, "lab1"_a, "lab2"_a, "kL"_a=1, "kC"_a=1, nb::kw_only(), "channel_axis"_a=-1);
    for (const char* name : {"xyz_tristimulus_values","separate_stains","combine_stains","rgb2hed","hed2rgb",
                             "convert_colorspace","deltaE_cie76","deltaE_ciede94","deltaE_ciede2000","deltaE_cmc"})
        names.append(name);
    bind_exposed_color(sub, names);
    bind_color_isp(sub, names);
    sub.attr("__all__") = names;
    slimcv::bind_api::register_color_comp_photo_ext(sub);
}
