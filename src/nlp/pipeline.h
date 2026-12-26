#pragma once

// Language-neutral entry points. Keep the existing Arabic C++ names available.
#include "arabic.h"
namespace crispnlp {
using Pipeline = crisparabic::Arabic;
using Options = crisparabic::Options;
using Doc = crisparabic::Doc;
using Token = crisparabic::Token;
using Sentence = crisparabic::Sentence;
using Entity = crisparabic::Entity;
using crisparabic::normalize;
using crisparabic::similarity;
using crisparabic::supported_language;
using crisparabic::tokenize;
} // namespace crispnlp
