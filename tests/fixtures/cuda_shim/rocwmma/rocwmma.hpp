// Stand-in for <rocwmma/rocwmma.hpp>: only the namespace, so HIP output that
// does not use rocWMMA compiles. Kernels that call rocwmma:: fail to build.
#pragma once
namespace rocwmma {}
