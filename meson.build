project(
  'gambits',
  'c',
  'cpp', 
  version: '0.1.0',
  license: 'LGPL-3.0-or-later',
  meson_version: '>=0.57.2',
  default_options: [
    'buildtype=debugoptimized',
    'default_library=both',
    'cpp_std=c++17',
    'c_std=c11',
    'cuda_std=c++17',
  ],
)
install = not (meson.is_subproject() and get_option('default_library') == 'static')
debug = get_option('buildtype')
gpu = get_option('gpu')
api_fortran = get_option('api_fortran')

lib_deps = []
inc_dirs = []
subdir('config')

inc_dirs += include_directories('include') 

# Collect source of the project
srcs = []
subdir('src')


# Library target
gambits_lib = library(
  meson.project_name(),
  sources: srcs,
  #version: meson.project_version(),
  dependencies: lib_deps,
  include_directories: inc_dirs,
  install: install,
  link_language: 'cpp',
)

gambits_inc = [gambits_lib.private_dir_include(), include_directories('include')]

gambits_dep = declare_dependency(
  link_with: gambits_lib,
  include_directories: inc_dirs,
  dependencies: lib_deps,
  variables: {'includedir': meson.current_source_dir() / 'include'},  
)

install = not (meson.is_subproject() and get_option('default_library') == 'static')
subdir('test')