"""Numbers inside English titles are spoken in English; every other number stays Hindi."""
import pytest

from penspace.normalize import normalize


@pytest.mark.parametrize("written, spoken", [
    ("द 4-आवर बॉडी। टिम फेरिस द्वारा लिखित।", "द फोर-आवर बॉडी।"),
    ("द 4-आवर शेफ देखने में", "द फोर-आवर शेफ देखने में"),
    ("यही 5 एएम क्लब की बुनियाद है।", "यही फाइव एएम क्लब की बुनियाद है।"),
    ("द 5 लेवल्स ऑफ लीडरशिप।", "द फाइव लेवल्स ऑफ लीडरशिप।"),
    ("द 15 कमिटमेंट्स ऑफ कॉन्शस लीडरशिप।", "द फिफ्टीन कमिटमेंट्स ऑफ"),
    ("द $100 स्टार्टअप।", "द हंड्रेड डॉलर स्टार्टअप।"),
    ("10% हैपियर।", "टेन परसेंट हैपियर।"),
])
def test_title_number_is_english(written, spoken):
    assert spoken in normalize(written, "Hindi")


@pytest.mark.parametrize("written, spoken", [
    ("सुबह 5 बजे उठिए।", "पाँच बजे"),
    ("अंतर्दृष्टि 4 में से 5।", "चार में से पाँच"),
    ("हफ्ते में 4 दिन।", "चार दिन"),
    ("10% लोग", "दस"),
])
def test_other_numbers_stay_hindi(written, spoken):
    assert spoken in normalize(written, "Hindi")
