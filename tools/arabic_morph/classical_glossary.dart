/// English glosses for terms used in classical religious and philosophical prose.
///
/// These glosses are keyed by CAMeL lemma or a known inflected headword. Several
/// senses may fit a lemma, so the surrounding text determines the meaning.
String? classicalArabicGloss(String lemma) =>
    classicalArabicTerms[lemma
        .replaceAll(_optionalMarks, '')
        .replaceAll('ٱ', 'ا')];

final _optionalMarks = RegExp(r'[ـً-ْٰ]');

const classicalArabicTerms = {
  'نبوة': 'prophethood / prophecy',
  'رسالة': 'epistle / message / prophetic mission',
  'ضلالة': 'error / going astray',
  'مذهب': 'school of thought / doctrine',
  'مذاهب': 'schools of thought / doctrines',
  'يقين': 'certainty',
  'تقليد': 'acceptance on authority / imitation',
  'متكلمون': 'speculative theologians',
  'متكلمين': 'speculative theologians',
  'تصوف': 'Sufism',
  'عقل': 'intellect / reason',
  'برهان': 'demonstration / proof',
  'وحي': 'revelation',
  'معرفة': 'knowledge / recognition',
  'ضروريات': 'necessary truths / necessities',
};
