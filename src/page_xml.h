// PAGE XML (2019-07-15) export of an OCR pipeline result.
#pragma once

#include "ocr_orchestrator.h"

#include <string>

namespace page_xml {

// UTF-8 text as XML content; characters that XML forbids become U+FFFD.
// Implemented in ocr_render.cpp.
std::string escape(const char * text);

// Lines carry their outline, or their box if the engine reports none. Consecutive lines
// of the reading order that lie below each other share a region. Returns an empty string
// when the coordinates do not belong to the input image (cleanup or upscaling ran).
std::string render(const ocr_orchestrator::result & page, const std::string & image_name);

} // namespace page_xml
