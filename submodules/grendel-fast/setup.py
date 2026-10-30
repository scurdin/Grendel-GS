# Kernels for Grendel's "fast" backend. fused_ssim (Rahul Goel, MIT, see
# csrc/fused_ssim/LICENSE) is built as its own module, since it needs
# --maxrregcount=32.
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

nvcc = ["-O3", "--use_fast_math"]
setup(
    name="grendel_fast",
    packages=["grendel_fast"],
    ext_modules=[
        CUDAExtension(
            "grendel_fast._C",
            ["csrc/ext.cpp", "csrc/tiles.cu", "csrc/sh.cu", "csrc/adam.cu",
             "csrc/raster_bwd.cu", "csrc/raster.cu", "csrc/raster_yang.cu",
             "csrc/route.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": nvcc},
        ),
        CUDAExtension(
            "grendel_fast._ssim",
            ["csrc/fused_ssim/ext.cpp", "csrc/fused_ssim/ssim.cu",
             "csrc/fused_ssim/band_loss.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": nvcc + ["--maxrregcount=32"]},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
