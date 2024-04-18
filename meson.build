project(
  'tc-gpu-purification',
  'c',
  'cpp',
  'cuda', 
  version: '0.0.0',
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

lib_deps = []


lib_deps += dependency('cuda', modules: ['cudart', 'cublas'])


inc_dirs = []
subdir('config')

inc_dirs += include_directories('include') 

# Collect source of the project
srcs = []
subdir('src')


#lib_deps += [dependency('boost'), dependency('cuda', version : '>=10', modules : ['cublas'])]
# Library target
tc_gpu_purification_lib = library(
  meson.project_name(),
  sources: srcs,
  #version: meson.project_version(),
  dependencies: lib_deps,
  include_directories: inc_dirs,
  install: install,
)
tc_gpu_purification_dep = declare_dependency(
  link_with: tc_gpu_purification_lib,
  include_directories: inc_dirs,
  dependencies: lib_deps,
  variables: {'includedir': meson.current_source_dir() / 'include'},  
)

install = not (meson.is_subproject() and get_option('default_library') == 'static')
