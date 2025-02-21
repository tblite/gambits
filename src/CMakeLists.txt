add_subdirectory(Mixer)
add_subdirectory(purification)

if(GPU)
    add_subdirectory(GPUSolver)
endif()

set(SRC_FILES ${SRC_FILES} PARENT_SCOPE)