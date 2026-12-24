from __future__ import annotations

from Cython.Build import cythonize
import numpy
from setuptools import Extension, setup


extensions = [
    Extension(
        "optical_networking_gym.optical.kernels.allocation_kernel",
        ["src/optical_networking_gym/optical/kernels/allocation_kernel.pyx"],
        include_dirs=[numpy.get_include()],
    ),
    Extension(
        "optical_networking_gym.optical.kernels.crosstalk_kernel",
        ["src/optical_networking_gym/optical/kernels/crosstalk_kernel.pyx"],
        include_dirs=[numpy.get_include()],
    ),
    Extension(
        "optical_networking_gym.optical.kernels.qot_kernel",
        ["src/optical_networking_gym/optical/kernels/qot_kernel.pyx"],
        include_dirs=[numpy.get_include()],
    ),
    Extension(
        "optical_networking_gym.runtime._request_analysis_kernels",
        ["src/optical_networking_gym/runtime/_request_analysis_kernels.pyx"],
        include_dirs=[numpy.get_include()],
    ),
]


setup(
    ext_modules=cythonize(
        extensions,
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "initializedcheck": False,
        },
    )
)
