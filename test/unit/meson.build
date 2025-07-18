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

test('diis',
    executable(
    '@0@-diis'.format(meson.project_name()),
    sources: files('diis.cpp'),
    dependencies: gambits_dep,
    link_language: 'cpp',
  ),
)

test('broyden',
    executable(
    '@0@-broyden'.format(meson.project_name()),
    sources: files('broyden.cpp'),
    dependencies: gambits_dep,
    link_language: 'cpp',
  ),
)


if (has_gpu)
  
  test('ao-mo-transform-gpu',
    executable(
    '@0@-ao-mo-transform-gpu'.format(meson.project_name()),
    sources: files('ao-mo-transform-gpu.cpp'),
    dependencies: gambits_dep,
    link_language: 'cpp',
  ),
)
endif