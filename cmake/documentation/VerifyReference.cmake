cmake_minimum_required(VERSION 3.20)

if(NOT EXISTS "${OUTPUT_DIR}/html/index.html")
    message(FATAL_ERROR "Doxygen did not generate the reference home page")
endif()

file(READ "${OUTPUT_DIR}/xml/index.xml" reference_index)

function(require_reference_entries directory pattern kind)
    file(GLOB items LIST_DIRECTORIES false RELATIVE "${directory}" "${directory}/${pattern}")
    if(NOT items)
        message(FATAL_ERROR "No ${kind} inputs found in ${directory}")
    endif()
    foreach(item IN LISTS items)
        string(FIND "${reference_index}" "kind=\"${kind}\"><name>${item}</name>" offset)
        if(offset EQUAL -1)
            message(FATAL_ERROR "Missing ${kind} in Doxygen's reference index: ${item}")
        endif()
    endforeach()
endfunction()

require_reference_entries("${SOURCE_DIR}/include/control_library" "*.hpp" file)
require_reference_entries("${SOURCE_DIR}/examples" "*.cpp" example)
