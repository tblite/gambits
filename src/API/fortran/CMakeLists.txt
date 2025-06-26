
set(dir ${CMAKE_CURRENT_SOURCE_DIR})

list(APPEND SRC_FILES
    ${dir}/context.f90
    ${dir}/gambits.f90
    ${dir}/mixer_broyden.f90
    ${dir}/mixer_diis.f90
)

set(SRC_FILES ${SRC_FILES} PARENT_SCOPE)