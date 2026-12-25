"""
Türkçe Doğal Dil Robot Komut Çözücü ve Normalizasyon Modülü.

Bu modül, mikrofondan veya STT motorundan gelen ham Türkçe talimatları
ManiSkill MultiShapeRelationalTask ortamının anlayabileceği yapılandırılmış
JSON komutlarına (slot extraction) dönüştürür.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein


def turkish_lower(text: str) -> str:
    """
    Türkçe büyük harfleri küçük harflere hatasız dönüştürür.
    Python varsayılan .lower() metodunun 'İ' ve 'I' harflerini bozmasını önler.
    """
    return text.replace("İ", "i").replace("I", "ı").lower()


# ManiSkill / MahutKol nesne tanımları
COLOR_MAP = {
    "kırmızı": "red",
    "kirmizi": "red",
    "yeşil": "green",
    "yesil": "green",
    "mavi": "blue",
}

MAX_COLOR_SHAPE_GAP = 35  # şekil, rengin bitiminden en fazla bu kadar karakter sonra aranır

SHAPE_PATTERNS = [
    # (kalıp, İngilizce karşılık)
    (r"\b(üçgen\s+prizma[a-zıüöçşğ]*|ucgen\s+prizma[a-zıüöçşğ]*)\b", "triangular_prism"),
    (r"\b(prizma[a-zıüöçşğ]*)\b", "triangular_prism"),
    (r"\b(üçgen[a-zıüöçşğ]*|ucgen[a-zıüöçşğ]*)\b", "triangular_prism"),
    (r"\b(silindir[a-zıüöçşğ]*)\b", "cylinder"),
    (r"\b(küp[a-zıüöçşğ]*|kup[a-zıüöçşğ]*)\b", "cube"),
]

RELATION_PATTERNS = [
    (r"\b(ön|on)(ü|üne|ünde|deki|ündeki)?\b", "FRONT"),
    (r"\b(arka)(sı|sına|sında|daki|sındaki)?\b", "BACK"),
    (r"\b(sol)(u|una|unda|daki|undaki)?\b", "LEFT"),
    (r"\b(sağ|sag)(ı|ına|ında|daki|i|ine|inde|ındaki|indeki)?\b", "RIGHT"),
    (r"\b(üst|ust|üzer|uzer|tepe)(ü|üne|ünde|i|ine|inde|si|sine|ündeki|indeki)?\b", "TOP"),
]

ACTION_PATTERNS = [
    # pick_and_place eylemleri: koy, bırak, yerleştir, taşı
    (r"\b(koy[a-zıüöçşğ]*|bırak[a-zıüöçşğ]*|birak[a-zıüöçşğ]*|yerleştir[a-zıüöçşğ]*|yerlestir[a-zıüöçşğ]*|taşı[a-zıüöçşğ]*|tasi[a-zıüöçşğ]*)\b", "place"),
    # push eylemleri: it, itele, kaydır, ittir
    (r"\b(it|itele[a-zıüöçşğ]*|kaydır[a-zıüöçşğ]*|kaydir[a-zıüöçşğ]*|ittir[a-zıüöçşğ]*)\b", "push"),
    # pick eylemleri: al, kaldır, tut
    # Not: "al" kısa olduğu için yalnızca emir/zarf-fiil çekimleri kabul edilir;
    # aksi halde "alt", "alan", "alana" gibi kelimeler yanlışlıkla pick sayılır.
    (r"\b(al|alın|alin|alınız|aliniz|alıp|alip|alır|alir|alsana|alabilir[a-zıüöçşğ]*|kaldır[a-zıüöçşğ]*|kaldir[a-zıüöçşğ]*|tut[a-zıüöçşğ]*)\b", "pick"),
]


# ---------------------------------------------------------------------------
# Bulanık (fuzzy) eşleme: STT yazım hatalarına karşı slot bazlı yedek çözümleme
# ---------------------------------------------------------------------------

_TR_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def fold_turkish(text: str) -> str:
    """Türkçe karakterleri ASCII karşılıklarına indirger (ç->c, ğ->g, ı->i, ö->o, ş->s, ü->u)."""
    return text.translate(_TR_FOLD)


# (kök, kategori, değer, düzeltmede yazılacak kanonik biçim)
# Kanonik biçimler mevcut kesin regex kalıplarının kesin olarak tanıdığı biçimlerdir.
FUZZY_LEXICON: List[Tuple[str, str, str, str]] = [
    ("kırmızı", "color", "red", "kırmızı"),
    ("yeşil", "color", "green", "yeşil"),
    ("mavi", "color", "blue", "mavi"),
    ("küp", "shape", "cube", "küp"),
    ("silindir", "shape", "cylinder", "silindir"),
    ("prizma", "shape", "triangular_prism", "prizma"),
    ("üçgen", "shape", "triangular_prism", "üçgen"),
    ("ön", "relation", "FRONT", "önüne"),
    ("arka", "relation", "BACK", "arkasına"),
    ("sol", "relation", "LEFT", "soluna"),
    ("sağ", "relation", "RIGHT", "sağına"),
    ("üst", "relation", "TOP", "üstüne"),
    ("üzer", "relation", "TOP", "üzerine"),
    ("koy", "action", "place", "koy"),
    ("bırak", "action", "place", "bırak"),
    ("yerleştir", "action", "place", "yerleştir"),
    ("taşı", "action", "place", "taşı"),
    ("it", "action", "push", "it"),
    ("itele", "action", "push", "itele"),
    ("ittir", "action", "push", "ittir"),
    ("kaydır", "action", "push", "kaydır"),
    ("al", "action", "pick", "al"),
    ("kaldır", "action", "pick", "kaldır"),
    ("tut", "action", "pick", "tut"),
]

# Kategori bazlı izinli ekler (ASCII'ye indirgenmiş; ünlü uyumu indirgemeyle 2 biçime düşer).
_NOUN_SUFFIXES = (
    "", "i", "u", "a", "e", "yi", "yu", "ya", "ye", "in", "un", "nin", "nun",
    "de", "da", "te", "ta", "den", "dan", "ten", "tan", "le", "la", "yle", "yla",
)
# Yön kelimelerinde yalın "u/i/a/e" ekleri bilinçli olarak YOK: "onu", "ona" gibi
# zamirler "ön" köküne düşmesin. Yön için iyelik + hal ekleri beklenir.
_RELATION_SUFFIXES = (
    "", "si", "su", "une", "una", "ine", "ina", "unde", "unda", "inde", "inda",
    "na", "ne", "nda", "nde", "ndaki", "ndeki",
    "undaki", "undeki", "indaki", "indeki", "sina", "sine", "sinda", "sinde",
    "sindaki", "sindeki",
)
_ACTION_SUFFIXES = ("", "in", "un", "iniz", "unuz", "ip", "up", "sana", "sene", "abilir", "ebilir")

SHORT_STEM_LENGTH = 3  # bu uzunluğa kadar olan köklerde harf hatasına izin verilmez

FUZZY_SUFFIXES: Dict[str, Tuple[str, ...]] = {
    "color": _NOUN_SUFFIXES,
    "shape": _NOUN_SUFFIXES,
    "relation": _RELATION_SUFFIXES,
    "action": _ACTION_SUFFIXES,
}

# Türkçe gösterim (onay sorusu üretimi için)
COLOR_TR = {"red": "kırmızı", "green": "yeşil", "blue": "mavi"}
SHAPE_TR = {"cube": "küp", "cylinder": "silindir", "triangular_prism": "üçgen prizma"}
RELATION_TR = {"FRONT": "önü", "BACK": "arkası", "LEFT": "solu", "RIGHT": "sağı", "TOP": "üstü"}

_VOWELS = "aeıioöuü"
# Büyük ünlü uyumu: kelimenin son ünlüsü -> ekteki dar ünlü
_VOWEL_HARMONY = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}


def _suffix_vowel(phrase: str) -> str:
    """Ünlü uyumuna göre eke gelecek dar ünlü (ı/i/u/ü)."""
    last_vowel = next((ch for ch in reversed(phrase) if ch in _VOWELS), "e")
    return _VOWEL_HARMONY[last_vowel]


def _question_particle(phrase: str) -> str:
    """Ünlü uyumuna göre soru eki (mı/mi/mu/mü)."""
    return "m" + _suffix_vowel(phrase)


def _genitive(phrase: str) -> str:
    """Basit Türkçe ilgi hali eki (küp -> küpün, prizma -> prizmanın)."""
    buffer_letter = "n" if phrase[-1] in _VOWELS else ""
    return phrase + buffer_letter + _suffix_vowel(phrase) + "n"


def _object_tr(color: str, shape: str) -> str:
    return f"{COLOR_TR[color]} {SHAPE_TR[shape]}"


class CommandParser:
    """Türkçe robot sesli komutlarını yapılandırılmış JSON nesnesine dönüştüren parser."""

    def __init__(
        self,
        enable_fuzzy: bool = True,
        accept_threshold: float = 85.0,
        reject_threshold: float = 75.0,
        ambiguity_margin: float = 5.0,
    ):
        """
        enable_fuzzy: Kesin eşleşme başarısız olduğunda bulanık eşleme yedeğini kullan.
        accept_threshold: Bu skorun (0-100) üstündeki bulanık eşleşmeler onaysız kabul edilir.
        reject_threshold: Bu skorun altındaki eşleşmeler reddedilir. Aradaki skorlar
            komutu valid=False + needs_confirmation=True yapar.
        ambiguity_margin: Farklı anlamlara giden iki aday bu kadar yakınsa token belirsiz sayılır.
        """
        self.enable_fuzzy = enable_fuzzy
        self.accept_threshold = accept_threshold
        self.reject_threshold = reject_threshold
        self.ambiguity_margin = ambiguity_margin

    def normalize_text(self, text: str) -> str:
        """Metni küçük harfe çevirir, noktalama işaretlerini temizler ve boşlukları düzenler."""
        if not text:
            return ""
        lowered = turkish_lower(text)
        without_punctuation = re.sub(r"[^\w\s]", " ", lowered)
        return re.sub(r"\s+", " ", without_punctuation).strip()

    @staticmethod
    def _nearest_shape(text: str) -> Optional[Tuple[int, str]]:
        """Metindeki ilk (aynı yerde başlıyorsa en uzun) şekil kelimesi: (bitiş konumu, şekil)."""
        matches = [(m.start(), m.end(), shape) for pattern, shape in SHAPE_PATTERNS
                   for m in re.finditer(pattern, text)]
        if not matches:
            return None
        _, end, shape = min(matches, key=lambda m: (m[0], -(m[1] - m[0])))
        return end, shape

    def extract_objects(self, text: str) -> List[Dict[str, Any]]:
        """
        Metin içindeki nesneleri (renk + şekil) sırasıyla tespit eder.
        Dönen liste elemanları:
        {
            "color": "red",
            "shape": "cube",
            "object_id": "red_cube",
            "start": int,
            "end": int,
            "matched_text": str
        }
        """
        norm_text = self.normalize_text(text)
        objects: List[Dict[str, Any]] = []
        for color_match in re.finditer(rf"\b({'|'.join(COLOR_MAP)})\b", norm_text):
            start, color_end = color_match.span()
            nearest = self._nearest_shape(norm_text[color_end:color_end + MAX_COLOR_SHAPE_GAP])
            if nearest is None:
                continue
            shape_end, shape = nearest
            end = color_end + shape_end
            if any(start < other["end"] and end > other["start"] for other in objects):
                continue  # "kırmızı mavi küp": aynı şekil iki renge birden sayılmaz
            color = COLOR_MAP[color_match.group(1)]
            objects.append({
                "color": color,
                "shape": shape,
                "object_id": f"{color}_{shape}",
                "start": start,
                "end": end,
                "matched_text": norm_text[start:end],
            })
        return objects

    def extract_relation(self, text: str) -> Optional[Tuple[str, int, int]]:
        """Metin içindeki uzamsal ilişkiyi (FRONT, BACK, LEFT, RIGHT, TOP) bulur: (yön, başlangıç, bitiş)."""
        norm_text = self.normalize_text(text)
        for pattern, relation in RELATION_PATTERNS:
            match = re.search(pattern, norm_text)
            if match:
                return relation, match.start(), match.end()
        return None

    def extract_actions(self, text: str) -> List[Tuple[str, int, int]]:
        """Metindeki eylem fiilleri, geçiş sırasıyla: (eylem, başlangıç, bitiş)."""
        norm_text = self.normalize_text(text)
        actions = [(action, m.start(), m.end()) for pattern, action in ACTION_PATTERNS
                   for m in re.finditer(pattern, norm_text)]
        return sorted(actions, key=lambda action: action[1])

    # ------------------------------------------------------------------
    # Bulanık eşleme yardımcıları
    # ------------------------------------------------------------------

    @staticmethod
    def _token_is_known(token: str) -> bool:
        """Token mevcut kesin kalıplardan biriyle tam olarak eşleşiyor mu?"""
        if token in COLOR_MAP:
            return True
        return any(re.fullmatch(pattern, token)
                   for pattern, _ in SHAPE_PATTERNS + RELATION_PATTERNS + ACTION_PATTERNS)

    @staticmethod
    def _stem_score(body: str, body_folded: str, stem: str, stem_folded: str) -> Optional[float]:
        """
        Kök adayı ile token gövdesinin benzerlik skoru (0-100) ya da uygun değilse None.

        - Kısa kökler (<=3 harf: al, it, ön, sol, sağ, küp, koy...): yalnızca ASCII
          yazımı farkına izin verilir, harf hatasına izin YOK. Ayrıca token'da Türkçe
          karakter varsa kökle birebir aynı olmalı ("köy" -> "koy" değil).
        - 4-5 harfli kökler: en fazla 1, 6+ harfli kökler: en fazla 2 düzenleme.
        - İlk harf (ASCII indirgenmiş) aynı olmalı; Whisper hataları genelde baştan değil.
        """
        if not body_folded or body_folded[0] != stem_folded[0]:
            return None
        if len(stem_folded) <= SHORT_STEM_LENGTH:
            same_letters = len(body) == len(stem) and all(
                b == s or (b.isascii() and fold_turkish(s) == b) for b, s in zip(body, stem))
            return 100.0 if same_letters else None
        max_edits = 1 if len(stem_folded) <= 5 else 2
        if Levenshtein.distance(body_folded, stem_folded) > max_edits:
            return None
        return float(fuzz.ratio(body_folded, stem_folded))

    def _best_match_per_value(self, token: str) -> List[Dict[str, Any]]:
        """Token'ın benzediği her sözlük değeri için en yüksek skorlu kök + ek eşleşmesi."""
        token_folded = fold_turkish(token)
        best: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for stem, category, value, surface in FUZZY_LEXICON:
            stem_folded = fold_turkish(stem)
            for suffix in FUZZY_SUFFIXES[category]:
                if not token_folded.endswith(suffix):
                    continue
                body_length = len(token) - len(suffix)
                if body_length == 0:
                    continue
                # Kısa yön kökleri eksiz kabul edilmez ("on" = 10, "sol" nota vb.);
                # eksiz biçimleri zaten kesin regex yakalıyor.
                if category == "relation" and not suffix and len(stem_folded) <= SHORT_STEM_LENGTH:
                    continue
                score = self._stem_score(token[:body_length], token_folded[:body_length], stem, stem_folded)
                if score is None:
                    continue
                previous = best.get((category, value))
                if previous is None or score > previous["score"]:
                    best[(category, value)] = {
                        "stem": stem,
                        "category": category,
                        "value": value,
                        "surface": surface,
                        "suffix": suffix,
                        "score": score,
                    }
        return list(best.values())

    def match_token(self, token: str) -> Optional[Dict[str, Any]]:
        """
        Tek bir token'ı (ör. "marvi", "silindrin", "sagina") renk/şekil/yön/eylem
        sözlüğüne bulanık olarak eşler. Türkçe ekler önce ayrılır (kök + ek).

        Dönüş: {stem, category, value, surface, suffix, score, ambiguous, alternatives}
        veya eşik altında/eşleşme yoksa None.
        """
        candidates = [c for c in self._best_match_per_value(token) if c["score"] >= self.reject_threshold]
        if not candidates:
            return None
        candidates.sort(key=lambda c: -c["score"])
        best, *others = candidates
        rivals = [c for c in others if best["score"] - c["score"] <= self.ambiguity_margin]
        best["ambiguous"] = bool(rivals)
        best["alternatives"] = [{"matched": c["stem"], "score": round(c["score"], 1)} for c in rivals]
        return best

    def _build_confirmation_prompt(
        self,
        weakest: Dict[str, Any],
        corrected_text: str,
        token_index: int,
        result: Dict[str, Any],
    ) -> str:
        """En düşük güvenli eşleşmeye göre kullanıcıya sorulacak soruyu üretir."""
        category = weakest["category"]
        phrase = weakest["surface"]
        if category in ("color", "shape"):
            # Token'ın hangi nesneye ait olduğunu karakter konumundan bul
            offset = sum(len(t) + 1 for t in corrected_text.split()[:token_index])
            for obj in self.extract_objects(corrected_text):
                if obj["start"] <= offset < obj["end"]:
                    phrase = _object_tr(obj["color"], obj["shape"])
                    break
        elif category == "relation" and result.get("details", {}).get("reference"):
            reference = result["details"]["reference"]
            reference_tr = _object_tr(reference["color"], reference["shape"])
            phrase = f"{_genitive(reference_tr)} {RELATION_TR[weakest['value']]}"
        elif category == "action":
            phrase = f"'{weakest['surface']}' eylemi"
        phrase = phrase[0].upper() + phrase[1:]
        return f"{phrase} {_question_particle(phrase)} demek istediniz?"

    def _match_unknown_tokens(self, tokens: List[str]) -> Dict[int, Dict[str, Any]]:
        """{token sırası: bulanık eşleşme}; kesin tanınan ya da hiçbir şeye benzemeyenler yer almaz."""
        matches = {}
        for i, token in enumerate(tokens):
            if len(token) < 2 or self._token_is_known(token):
                continue
            match = self.match_token(token)
            if match is not None:
                matches[i] = match
        return matches

    @staticmethod
    def _describe_match(token: str, match: Dict[str, Any]) -> Dict[str, Any]:
        """details["fuzzy_matches"] kaydı."""
        entry = {
            "token": token,
            "matched": match["stem"],
            "category": match["category"],
            "value": match["value"],
            "score": round(match["score"], 1),
        }
        if match["ambiguous"]:
            entry["ambiguous"] = True
            entry["alternatives"] = match["alternatives"]
        return entry

    def _fuzzy_parse(self, text: str, norm_text: str, exact_result: Dict[str, Any]) -> Dict[str, Any]:
        """Token bazlı bulanık düzeltme yapıp kesin çözümleyiciyi düzeltilmiş metinle tekrar çalıştırır."""
        tokens = norm_text.split()
        matches = self._match_unknown_tokens(tokens)
        if not matches:
            return exact_result

        corrected_text = " ".join(matches[i]["surface"] if i in matches else token for i, token in enumerate(tokens))
        fuzzy_matches = [self._describe_match(tokens[i], match) for i, match in matches.items()]
        result = self._parse_exact(corrected_text)
        result["raw_text"] = text
        result["normalized_text"] = norm_text
        result["details"].update(corrected_text=corrected_text, fuzzy_matches=fuzzy_matches)
        if not result["valid"]:
            # Düzeltmeye rağmen çözülemedi: kesin çözümleyicinin hata mesajını koru
            return result

        min_score = min(entry["score"] for entry in fuzzy_matches)
        result["confidence"] = round(result["confidence"] * min_score / 100.0, 3)
        any_ambiguous = any(match["ambiguous"] for match in matches.values())
        if any_ambiguous or min_score < self.accept_threshold:
            # Onay, en zayıf eşleşme için sorulur (belirsizler öncelikli)
            weakest_index = min(matches, key=lambda i: (not matches[i]["ambiguous"], matches[i]["score"]))
            weakest = matches[weakest_index]
            prompt = self._build_confirmation_prompt(weakest, corrected_text, weakest_index, result)
            reason = "belirsiz" if weakest["ambiguous"] else f"düşük güvenli (%{weakest['score']:.0f})"
            result["valid"] = False
            result["needs_confirmation"] = True
            result["confirmation_prompt"] = prompt
            result["error"] = (
                f"'{tokens[weakest_index]}' kelimesi '{weakest['stem']}' olarak {reason} eşleşti; "
                f"onay gerekli. {prompt}"
            )
        return result

    # ------------------------------------------------------------------
    # Ana giriş noktası
    # ------------------------------------------------------------------

    def parse(self, text: str) -> Dict[str, Any]:
        """
        Kullanıcıdan gelen ham metni yapılandırılmış JSON robot komutuna çevirir.

        Önce kesin (regex) çözümleme denenir. Başarısız olursa ve enable_fuzzy açıksa
        token bazlı bulanık eşleme ile STT yazım hataları ("marvi", "kırmzı") düzeltilir.
        Bulanık eşleşmeler details["fuzzy_matches"] içinde raporlanır; düşük güvenli veya
        belirsiz eşleşmelerde valid=False ve needs_confirmation=True döner.
        """
        norm_text = self.normalize_text(text)
        result = self._parse_exact(text)
        if not norm_text or not self.enable_fuzzy:
            return result
        if not result["valid"]:
            return self._fuzzy_parse(text, norm_text, result)

        # Kesin çözüm geçerli olsa bile, tanınmayan bir token bulanık olarak bir slota
        # eşleşiyorsa ve farklı bir komut ortaya çıkıyorsa kesin sonuç eksik okumadır.
        # Örn. "kırmızı küpü al yeşil silindirin üstne koy" kesin çözümde yön kaçtığı
        # için sessizce "pick red_cube" olurdu.
        fuzzy_result = self._fuzzy_parse(text, norm_text, result)
        if fuzzy_result is result:
            return result
        slots = ("action", "manipulated_object", "reference_object", "relation")
        if any(fuzzy_result[k] != result[k] for k in slots) and (
            fuzzy_result["valid"] or fuzzy_result["needs_confirmation"]
        ):
            return fuzzy_result
        return result

    @staticmethod
    def _decide_action(action_names: List[str], has_target: bool) -> Optional[str]:
        """`has_target`: referans nesne ve yön ikisi de söylendi; o zaman "al" da taşıma demektir."""
        if "place" in action_names or ("pick" in action_names and has_target):
            return "pick_and_place"
        if "push" in action_names:
            return "push"
        if "pick" in action_names:
            return "pick"
        return None

    @staticmethod
    def _find_error(action: Optional[str], reference: Optional[str], relation: Optional[str]) -> Optional[str]:
        """Komutta eksik olanı anlatan mesaj; eksik yoksa None."""
        if action is None:
            return "Metinde geçerli bir eylem fiili (al, koy, it, taşı, kaldır vb.) bulunamadı"
        if action != "pick_and_place":
            return None
        if not reference:
            return "Hedef referans nesne (örn. yeşil silindirin) belirtilmedi"
        if not relation:
            return f"Hedef referans nesne ({reference}) belirtildi ancak yön (sağına, soluna vb.) bulunamadı"
        return None

    def _parse_exact(self, text: str) -> Dict[str, Any]:
        """Yalnızca kesin regex/COLOR_MAP eşleşmeleriyle çözümleme (bulanık eşleme yok)."""
        norm_text = self.normalize_text(text)
        result: Dict[str, Any] = {
            "raw_text": text,
            "normalized_text": norm_text,
            "action": None,
            "manipulated_object": None,
            "reference_object": None,
            "relation": None,
            "target_slot": None,
            "valid": False,
            "confidence": 0.0,
            "details": {},
            "error": None,
            "needs_confirmation": False,
            "confirmation_prompt": None,
        }
        if not norm_text:
            result["error"] = "Boş girdi"
            return result
        objects = self.extract_objects(norm_text)
        if not objects:
            result["error"] = "Metinde geçerli bir robot manipülasyon nesnesi bulunamadı"
            return result

        # Cümlede ilk geçen nesne taşınır, ikincisi referanstır
        object_details = [{key: obj[key] for key in ("color", "shape", "object_id")} for obj in objects]
        manipulated = object_details[0]
        reference = object_details[1] if len(objects) > 1 else None
        reference_id = reference["object_id"] if reference else None
        relation_match = self.extract_relation(norm_text)
        relation = relation_match[0] if relation_match else None
        target_slot = f"{reference_id}_{relation}" if reference_id and relation else None
        action_names = [name for name, _, _ in self.extract_actions(norm_text)]
        action = self._decide_action(action_names, has_target=target_slot is not None)

        error = self._find_error(action, reference_id, relation)
        if error:
            result["error"] = error
            return result
        result.update({
            "action": action,
            "manipulated_object": manipulated["object_id"],
            "reference_object": reference_id,
            "relation": relation,
            "target_slot": target_slot,
            "valid": True,
            "confidence": 1.0,
            "details": {
                "manipulated": manipulated,
                "reference": reference,
                "relation": relation,
                "all_objects": [obj["object_id"] for obj in objects],
                "action_raw": action_names,
            },
        })
        return result
