find_package(Python REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 CONFIG REQUIRED)

string(REPLACE "${PROJECT_SOURCE_DIR}" "${CMAKE_OUTPUT_DIRECTORY}"
       ntn_semcom_out "${CMAKE_CURRENT_SOURCE_DIR}")

build_exec(
    EXECNAME ntn-semcom
    EXECNAME_PREFIX scratch_ntn-semcom_
    SOURCE_FILES ${CMAKE_CURRENT_SOURCE_DIR}/simulation.cc
    LIBRARIES_TO_LINK ${libntn-observability} ${libntn-constellation} ${libns3-ai-ntn}
    EXECUTABLE_DIRECTORY_PATH ${ntn_semcom_out}/
)

ns3ai_add_pybind_module(semcom_bridge bridge.cc)
set_target_properties(semcom_bridge PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

if (TARGET scratch_ntn-semcom_ntn-semcom)
    add_dependencies(scratch_ntn-semcom_ntn-semcom semcom_bridge)
endif()