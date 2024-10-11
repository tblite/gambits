project(
  'tc-purification',
  'c',
  'cpp',
  'cuda', 
  version: '0.1.0',
  license: 'LGPL-3.0-or-later',
  meson_version: '>=0.57.2',
  default_options: [
    'buildtype=debugoptimized',
    'default_library=both',
    'cpp_std=c++17'
  ],
)
install = not (meson.is_subproject() and get_option('default_library') == 'static')

gpu = get_option('gpu')
message(gpu)
lib_deps = []
if gpu == true
  has_nvcc = add_languages('cuda', native: false)
  cuda = dependency('cuda', modules: ['cudart', 'cublas', 'cusolver'])
  cudast = import('unstable-cuda')
  add_project_arguments(['-use_fast_math', '-gencode=arch=compute_86,code=sm_86', '-gencode=arch=compute_75,code=sm_75', '--allow-unsupported-compiler', '-ccbin', '/mnt/group-lib/intel_oneAPI/compiler/2023.2.0/linux/bin/intel64/icpc'], language: 'cuda')
  lib_deps += cuda
  add_project_arguments(['-D_CUDA'], language: ['cuda', 'cpp'])
  add_project_arguments(['-diag-disable=2282'], language: ['cpp'])
  
endif


inc_dirs = []
subdir('config')

inc_dirs += include_directories('include') 

# Collect source of the project
srcs = []
subdir('src')


# Library target
tc_purification_lib = library(
  meson.project_name(),
  sources: srcs,
  #version: meson.project_version(),
  dependencies: lib_deps,
  include_directories: inc_dirs,
  install: install,
  link_language: 'cpp',
)
tc_purification_dep = declare_dependency(
  link_with: tc_purification_lib,
  include_directories: inc_dirs,
  dependencies: lib_deps,
  variables: {'includedir': meson.current_source_dir() / 'include'},  
)

install = not (meson.is_subproject() and get_option('default_library') == 'static')
