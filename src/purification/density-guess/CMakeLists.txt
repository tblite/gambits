set(dir ${CMAKE_CURRENT_SOURCE_DIR})

list(APPEND SRC_FILES
    ${dir}/gershgorin.cpp
    ${dir}/guess.cpp
    ${dir}/orbital-energy.cpp
)

if(GPU)
    list(APPEND SRC_FILES
    ${dir}/gershgorin-gpu.cpp
    )
endif()

set(SRC_FILES ${SRC_FILES} PARENT_SCOPE)