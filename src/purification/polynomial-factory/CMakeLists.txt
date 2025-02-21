if(GPU)
    add_subdirectory(custom-gpu-kernel)
    add_subdirectory(mixed)
endif()


add_subdirectory(pure)

set(dir ${CMAKE_CURRENT_SOURCE_DIR})

list(APPEND SRC_FILES
    ${dir}/base.cpp
)

set(SRC_FILES ${SRC_FILES} PARENT_SCOPE)