#pragma once

#ifdef __EMSCRIPTEN__
#include <fenv.h>
#ifndef FE_INVALID
#define FE_INVALID 0
#endif
#ifndef FE_DIVBYZERO
#define FE_DIVBYZERO 0
#endif
#ifndef FE_OVERFLOW
#define FE_OVERFLOW 0
#endif
#ifndef FE_UNDERFLOW
#define FE_UNDERFLOW 0
#endif
#ifndef FE_INEXACT
#define FE_INEXACT 0
#endif
#ifdef __cplusplus
#include <algorithm>
#include <cfenv>
#include <numeric>
#include <utility>
#endif
#endif
