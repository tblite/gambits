test('ao-mo-transform',
    executable(
    '@0@-ao-mo-transform'.format(meson.project_name()),
    sources: files('ao-mo-transform.cpp'),
    dependencies: gambits_dep,
    link_language: 'cpp',
  ),
)

test('guess',
    executable(
    '@0@-guess'.format(meson.project_name()),
    sources: files('guess.cpp'),
    dependencies: gambits_dep,
    link_language: 'cpp',
  ),
)

test('polynomial',
    executable(
    '@0@-polynomial'.format(meson.project_name()),
    sources: files('polynomials.cpp'),
    dependencies: gambits_dep,
    link_language: 'cpp',
  ),
)

if (gpu)
  
  test('ao-mo-transform-gpu',
    executable(
    '@0@-ao-mo-transform-gpu'.format(meson.project_name()),
    sources: files('ao-mo-transform-gpu.cpp'),
    dependencies: gambits_dep,
    link_language: 'cpp',
  ),
)
endif