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

# Check ordinary local Markdown links in the distributed guides. The same guides
# are installed together with README, CONTRIBUTING, LICENSE and example sources.
# Source-only evidence (tests, build logs, scripts) should be named as code paths,
# not as relative hyperlinks which would be broken in a binary installation.
# This intentionally recognizes only inline links with plain, space-free paths;
# it does not fetch external URLs or try to parse Markdown anchors.
file(GLOB_RECURSE guides LIST_DIRECTORIES false "${SOURCE_DIR}/docs/*.md")
list(APPEND guides "${SOURCE_DIR}/README.md" "${SOURCE_DIR}/CONTRIBUTING.md")
foreach(guide IN LISTS guides)
    file(READ "${guide}" markdown)
    get_filename_component(directory "${guide}" DIRECTORY)
    string(REGEX MATCHALL "\\[[^]\n]+\\]\\([^ )\n]+\\)" links "${markdown}")
    foreach(link IN LISTS links)
        string(REGEX REPLACE "^\\[[^]]+\\]\\(([^ )]+)\\)$" "\\1" target "${link}")
        if(target MATCHES "^[A-Za-z][A-Za-z0-9+.-]*:|^#")
            continue()
        endif()
        string(REGEX REPLACE "#.*$" "" target "${target}")
        # Ignore code-like constructs; check plain path or filename destinations.
        if(NOT target MATCHES "[/]|[.][A-Za-z0-9]+$")
            continue()
        endif()
        get_filename_component(resolved "${target}" ABSOLUTE BASE_DIR "${directory}")
        if(NOT EXISTS "${resolved}")
            message(FATAL_ERROR "Broken local guide link in ${guide}: ${target}")
        endif()
        file(RELATIVE_PATH relative "${SOURCE_DIR}" "${resolved}")
        if(NOT relative MATCHES "^(docs/|examples/|README[.]md$|CONTRIBUTING[.]md$|LICENSE$)")
            message(FATAL_ERROR "Guide link would be missing from the installed package in ${guide}: ${target}")
        endif()
    endforeach()
endforeach()
