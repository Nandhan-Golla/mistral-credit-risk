from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='finaccess_titan',
    ext_modules=[
        CppExtension(
            name='finaccess_data', 
            sources=['src/csrc/bindings.cpp', 'src/csrc/data_orchestrator.cpp'],
            extra_compile_args=['-O3', '-std=c++17']
        ),
        CppExtension(
            name='finaccess_inference', 
            sources=['src/csrc/inference_engine.cpp'],
            extra_compile_args=['-O3', '-std=c++17']
        ),
        CppExtension(
            name='finaccess_v4', 
            sources=['src/csrc/titan_v4_ext.cpp'],
            extra_compile_args=['-O3', '-std=c++17']
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)