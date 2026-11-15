# Warp-culled rasterizers of the fast backend (branch faster / yang-raster,
# submodules/grendel-fast), for Grendel's gsplat backend. Its own package name,
# so it can be installed next to grendel_fast in the same venv.
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

nvcc = ["-O3", "--use_fast_math"]
setup(
    name="warp_raster",
    packages=["warp_raster"],
    ext_modules=[
        CUDAExtension(
            "warp_raster._C",
            ["csrc/ext.cpp", "csrc/raster.cu", "csrc/raster_yang.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": nvcc},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
