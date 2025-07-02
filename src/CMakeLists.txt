add_subdirectory(Mixer)
add_subdirectory(purification)
add_subdirectory(utils)

if(GPU)
    add_subdirectory(GPUSolver)
endif()

if(FORTRAN_API)
    message(STATUS "Building Fortran API")
    add_subdirectory(API)
endif()

set(SRC_FILES ${SRC_FILES} PARENT_SCOPE)
