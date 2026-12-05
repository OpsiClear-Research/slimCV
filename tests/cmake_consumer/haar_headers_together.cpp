#include <slimcv/draw_haar_like_feature.hpp>
#include <slimcv/haar_like_features.hpp>
#include <type_traits>
static_assert(!std::is_same_v<slimcv::HaarRectangle, slimcv::HaarLikeRectangle>);
static_assert(!std::is_same_v<slimcv::HaarFeature, slimcv::HaarLikeFeature>);
