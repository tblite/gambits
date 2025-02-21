add_subdirectory(ao-mo-transform)
add_subdirectory(density-guess)
add_subdirectory(dmp-schemes)
add_subdirectory(polynomial-factory)

set(dir ${CMAKE_CURRENT_SOURCE_DIR})

list(APPEND SRC_FILES
    ${dir}/base.cpp
    ${dir}/grad.cpp
    ${dir}/purification.cpp
)

set(SRC_FILES ${SRC_FILES} PARENT_SCOPE)